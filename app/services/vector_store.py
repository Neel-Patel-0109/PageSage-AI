"""
Purpose: Persistent ChromaDB vector store wrapper for PageSage AI (Phase 3).

Critical architectural rules enforced by this module:
1. ONE persistent local collection (`pagesage_documents`) in `data/chroma_db/`.
2. Multi-PDF retention: Uploading a new PDF ONLY appends/upserts that document's
   chunks — it NEVER clears, resets, or recreates the collection.
3. Document-specific deletion: Deleting one PDF removes ONLY records matching
   `where={"document_id": document_id}` and verifies zero remain.
4. Model/version guard: Refuses to mix embeddings produced by a different
   model, version, dimension, or normalization setting.
5. Strict metadata & vector validation: Rejects `None`/nested metadata and
   rejects NaN/Inf/wrong-dimension vectors before touching ChromaDB.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

from app.schemas import ChunkRecord

logger = logging.getLogger("pagesage.vector_store")

REQUIRED_METADATA_KEYS = (
    "document_id",
    "filename",
    "page_number",
    "chunk_id",
    "chunk_index",
    "embedding_model",
    "embedding_version",
)


class VectorStoreError(RuntimeError):
    """Raised for ChromaDB initialization, compatibility, or storage errors."""


class VectorStore:
    """
    Wrapper around a single persistent ChromaDB collection.

    Why a single collection?
    All uploaded PDFs live together inside `pagesage_documents`, tagged with
    `document_id`, `filename`, `page_number`, and `subject`. That lets Phase 4
    search across ALL PDFs, one selected PDF, or a subset of PDFs effortlessly.
    """

    def __init__(
        self,
        persist_dir: Path,
        *,
        collection_name: str = "pagesage_documents",
        embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
        embedding_version: str = "qwen3-emb-0.6b-v1",
        embedding_dim: int = 1024,
        normalized: bool = True,
    ) -> None:
        self.persist_dir = Path(persist_dir).resolve()
        self.collection_name = collection_name.strip()
        self.embedding_model = embedding_model.strip()
        self.embedding_version = embedding_version.strip()
        self.embedding_dim = int(embedding_dim)
        self.normalized = bool(normalized)

        if not self.collection_name:
            raise ValueError("collection_name must not be empty.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")

        self._client: Any = None
        self._collection: Any = None

    def _ensure_open(self) -> Any:
        """Lazily initialize the persistent ChromaDB client and collection."""
        if self._collection is not None:
            return self._collection

        try:
            import chromadb  # type: ignore
            from chromadb.config import Settings as ChromaSettings  # type: ignore
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB is not installed or failed to import ({type(exc).__name__})."
            ) from exc

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
            )
            collection_metadata = {
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model,
                "embedding_version": self.embedding_version,
                "embedding_dim": self.embedding_dim,
                "normalized": self.normalized,
            }
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata=collection_metadata,
            )
            self._validate_collection_compatibility(self._collection)
            return self._collection
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize persistent ChromaDB collection '{self.collection_name}': "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _validate_collection_compatibility(self, collection: Any) -> None:
        """
        Ensure an existing non-empty collection uses the same embedding model,
        version, dimension, and normalization setting before mixing vectors.
        """
        existing_count = int(collection.count())
        meta = dict(getattr(collection, "metadata", None) or {})
        if existing_count == 0 or not meta:
            return

        checks = {
            "embedding_model": self.embedding_model,
            "embedding_version": self.embedding_version,
            "embedding_dim": self.embedding_dim,
            "normalized": self.normalized,
        }
        mismatches: list[str] = []
        for key, expected in checks.items():
            if key in meta and meta[key] != expected:
                mismatches.append(f"{key}: stored={meta[key]!r} != configured={expected!r}")

        if mismatches:
            raise VectorStoreError(
                "Incompatible embedding configuration for existing ChromaDB collection "
                f"'{self.collection_name}' ({existing_count} stored chunks). "
                "Cannot mix different vector spaces. Details: " + "; ".join(mismatches)
            )

    def _validate_vector(self, vector: Sequence[float], chunk_id: str) -> list[float]:
        """Verify vector length and ensure every component is a finite float."""
        if len(vector) != self.embedding_dim:
            raise ValueError(
                f"Vector dimension mismatch for {chunk_id}: got {len(vector)}, "
                f"expected {self.embedding_dim}."
            )
        cleaned: list[float] = []
        for value in vector:
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite embedding value ({fval!r}) detected in {chunk_id}.")
            cleaned.append(fval)
        return cleaned

    @staticmethod
    def _validate_metadata(metadata: dict[str, Any], chunk_id: str) -> dict[str, str | int | float | bool]:
        """Enforce ChromaDB-safe scalar metadata types and required citation keys."""
        for key in REQUIRED_METADATA_KEYS:
            if key not in metadata or metadata[key] is None or metadata[key] == "":
                raise ValueError(f"Chunk {chunk_id} is missing required metadata key '{key}'.")

        validated: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Invalid metadata key {key!r} on chunk {chunk_id}.")
            if isinstance(value, (str, int, float, bool)):
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Non-finite float metadata '{key}' on chunk {chunk_id}.")
                validated[key] = value
            else:
                raise ValueError(
                    f"Unsupported metadata type for '{key}' on chunk {chunk_id}: "
                    f"{type(value).__name__}. ChromaDB allows only str/int/float/bool."
                )
        return validated

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """
        Insert or update chunks for a document WITHOUT clearing other PDFs.

        Returns the number of chunks upserted.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk/embedding count mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
            )
        if not chunks:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        vectors: list[list[float]] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        seen_ids: set[str] = set()

        for chunk, raw_vec in zip(chunks, embeddings):
            if not chunk.text.strip():
                raise ValueError(f"Cannot store empty chunk text for {chunk.chunk_id}.")
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id '{chunk.chunk_id}' detected in batch.")
            seen_ids.add(chunk.chunk_id)

            raw_meta = chunk.to_chroma_metadata(
                embedding_model=self.embedding_model,
                embedding_version=self.embedding_version,
                embedding_dim=self.embedding_dim,
                normalized=self.normalized,
            )
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            vectors.append(self._validate_vector(raw_vec, chunk.chunk_id))
            metadatas.append(self._validate_metadata(raw_meta, chunk.chunk_id))

        collection = self._ensure_open()
        try:
            collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=vectors,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB upsert failed for {len(ids)} chunk(s): {type(exc).__name__}: {exc}"
            ) from exc

        logger.info("Upserted %d chunk(s) into ChromaDB collection '%s'.", len(ids), self.collection_name)
        return len(ids)

    def count_total(self) -> int:
        """Return total stored chunks across ALL documents in the collection."""
        collection = self._ensure_open()
        return int(collection.count())

    def count_by_document(self, document_id: str) -> int:
        """Return how many stored chunks currently belong to `document_id`."""
        doc_id = str(document_id).strip()
        if not doc_id:
            return 0
        collection = self._ensure_open()
        result = collection.get(where={"document_id": doc_id}, include=[])
        ids = result.get("ids") or []
        return len(ids)

    def get_by_document(
        self,
        document_id: str,
        *,
        include_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Fetch stored chunk records for one specific document ID."""
        doc_id = str(document_id).strip()
        if not doc_id:
            raise ValueError("document_id must not be empty.")
        collection = self._ensure_open()
        includes = ["documents", "metadatas"]
        if include_embeddings:
            includes.append("embeddings")
        return collection.get(where={"document_id": doc_id}, include=includes)

    def iter_all_chunks(
        self,
        *,
        batch_size: int = 200,
        document_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Read stored chunk texts and metadata from ChromaDB in manageable batches.

        Used by `BM25Retriever` to construct/rebuild the in-memory lexical index
        directly from persistent ChromaDB without loading embedding vectors.
        """
        collection = self._ensure_open()
        total = int(collection.count())
        if total == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if document_ids is not None:
            clean_ids = [str(d).strip() for d in document_ids if str(d).strip()]
            if not clean_ids:
                return []
            if len(clean_ids) == 1:
                where_filter = {"document_id": clean_ids[0]}
            else:
                where_filter = {"document_id": {"$in": clean_ids}}

        safe_batch = max(1, int(batch_size))
        records: list[dict[str, Any]] = []
        offset = 0
        while True:
            kwargs: dict[str, Any] = {
                "include": ["documents", "metadatas"],
                "limit": safe_batch,
                "offset": offset,
            }
            if where_filter is not None:
                kwargs["where"] = where_filter
            batch = collection.get(**kwargs)
            ids = list(batch.get("ids") or [])
            if not ids:
                break
            docs = list(batch.get("documents") or [])
            metas = list(batch.get("metadatas") or [])
            for idx, chunk_id in enumerate(ids):
                text = docs[idx] if idx < len(docs) and docs[idx] is not None else ""
                meta = dict(metas[idx]) if idx < len(metas) and metas[idx] else {}
                records.append({"chunk_id": str(chunk_id), "text": str(text), "metadata": meta})
            if len(ids) < safe_batch:
                break
            offset += len(ids)
        return records

    def get_document_ids(self) -> list[str]:
        """Return sorted list of unique `document_id` values present in ChromaDB."""
        collection = self._ensure_open()
        if int(collection.count()) == 0:
            return []
        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        doc_ids = {
            str(meta["document_id"])
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("document_id")
        }
        return sorted(doc_ids)

    def query_by_vector(
        self,
        query_vector: Sequence[float],
        *,
        n_results: int = 5,
        document_ids: Sequence[str] | None = None,
        subject: str | None = None,
    ) -> dict[str, Any]:
        """
        Minimal vector query helper ready for Phase 4 dense retrieval.

        Supports searching across all PDFs, one PDF, multiple PDFs (`$in`),
        or a specific subject metadata filter.
        """
        validated_vec = self._validate_vector(query_vector, "query")
        collection = self._ensure_open()
        total = int(collection.count())
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        conditions: list[dict[str, Any]] = []
        if document_ids:
            clean_ids = [str(d).strip() for d in document_ids if str(d).strip()]
            if len(clean_ids) == 1:
                conditions.append({"document_id": clean_ids[0]})
            elif len(clean_ids) > 1:
                conditions.append({"document_id": {"$in": clean_ids}})
        if subject and subject.strip():
            conditions.append({"subject": subject.strip()})

        where_filter: dict[str, Any] | None = None
        if len(conditions) == 1:
            where_filter = conditions[0]
        elif len(conditions) > 1:
            where_filter = {"$and": conditions}

        safe_n = max(1, min(int(n_results), total))
        kwargs: dict[str, Any] = {
            "query_embeddings": [validated_vec],
            "n_results": safe_n,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter
        return collection.query(**kwargs)

    def delete_document(self, document_id: str) -> int:
        """
        Delete ONLY chunks belonging to `document_id`.

        Never deletes or resets the collection. Verifies afterward that zero
        chunks remain for `document_id`.
        """
        doc_id = str(document_id).strip()
        if not doc_id:
            raise ValueError("document_id must not be empty.")

        collection = self._ensure_open()
        before_count = self.count_by_document(doc_id)
        if before_count == 0:
            return 0

        try:
            collection.delete(where={"document_id": doc_id})
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete ChromaDB chunks for '{doc_id}': {type(exc).__name__}: {exc}"
            ) from exc

        remaining = self.count_by_document(doc_id)
        if remaining != 0:
            raise VectorStoreError(
                f"Incomplete ChromaDB deletion for '{doc_id}': {remaining} chunk(s) still remain."
            )

        logger.info(
            "Deleted %d chunk(s) for document '%s' from collection '%s'.",
            before_count,
            doc_id,
            self.collection_name,
        )
        return before_count

    def get_stats(self) -> dict[str, Any]:
        """Return real live collection statistics (zero hardcoded values)."""
        collection = self._ensure_open()
        meta = dict(getattr(collection, "metadata", None) or {})
        return {
            "collection_name": self.collection_name,
            "total_embeddings": int(collection.count()),
            "stored_document_ids": self.get_document_ids(),
            "embedding_model": meta.get("embedding_model", self.embedding_model),
            "embedding_version": meta.get("embedding_version", self.embedding_version),
            "embedding_dim": meta.get("embedding_dim", self.embedding_dim),
            "normalized": meta.get("normalized", self.normalized),
        }

    def close(self) -> None:
        """Release references to the ChromaDB client/collection cleanly."""
        self._collection = None
        self._client = None
