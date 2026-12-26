"""
Purpose: Coordinates the full Phase 3 pipeline for a single processed document.

Flow:
  Phase 2 extracted JSON
    -> validate document exists in SQLite
    -> status = 'chunking'   -> structure-aware chunking (`chunker.py`)
    -> status = 'embedding'  -> batched CPU encoding (`embedding_service.py`)
    -> status = 'storing'    -> persistent ChromaDB upsert (`vector_store.py`)
    -> sync SQLite `chunks` catalog + status = 'completed'
    (On any error -> status = 'failed' with clear error message; never fakes success.)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from app.database import get_connection, utc_now_iso
from app.schemas import ChunkRecord, DocumentEmbeddingStatus
from app.services.chunker import chunk_document
from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger("pagesage.embedding_pipeline")


def _get_process_memory_mb() -> float | None:
    """Measure current Python process RSS memory in MB via psutil."""
    try:
        import psutil  # type: ignore

        rss_bytes = psutil.Process().memory_info().rss
        return round(rss_bytes / (1024 * 1024), 2)
    except Exception:
        return None


def _update_document_fields(db_path: Path, document_id: str, **fields: Any) -> None:
    """Safely update selected columns on one `documents` row."""
    if not fields:
        return
    fields["updated_at"] = utc_now_iso()
    columns = ", ".join(f"{col} = ?" for col in fields.keys())
    values = list(fields.values()) + [document_id]
    with get_connection(db_path) as conn:
        conn.execute(f"UPDATE documents SET {columns} WHERE document_id = ?", values)


def _replace_pending_chunk_rows(db_path: Path, document_id: str, chunks: list[ChunkRecord]) -> None:
    """
    Replace SQLite `chunks` metadata rows for `document_id` with `pending` status.

    Note: Does NOT store large embedding vectors in SQLite.
    """
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.executemany(
            """
            INSERT INTO chunks (
                chunk_id, document_id, chunk_index, page_number, page_range,
                section_heading, content_type, extraction_method, token_count,
                text_preview, embedding_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.chunk_index,
                    chunk.page_number,
                    chunk.page_range,
                    chunk.section_heading,
                    chunk.content_type,
                    chunk.extraction_method,
                    chunk.token_count,
                    chunk.text[:240],
                    "pending",
                    now,
                )
                for chunk in chunks
            ],
        )


def _mark_chunks_status(db_path: Path, document_id: str, status: str) -> None:
    """Update `embedding_status` for all SQLite chunk rows belonging to `document_id`."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE chunks SET embedding_status = ? WHERE document_id = ?",
            (status, document_id),
        )


class EmbeddingPipeline:
    """Coordinates chunking, embedding, ChromaDB persistence, and SQLite sync."""

    def __init__(
        self,
        *,
        db_path: Path,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        target_tokens: int = 500,
        overlap_tokens: int = 75,
        min_tokens: int = 40,
        max_tokens: int = 650,
    ) -> None:
        self.db_path = Path(db_path)
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def _get_existing_document(self, document_id: str) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT document_id, original_filename, total_pages FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        if row is None:
            raise ValueError(
                f"Document '{document_id}' does not exist in SQLite. "
                "Register document metadata before running embeddings."
            )
        return dict(row)

    def _remove_stale_chroma_chunks(self, document_id: str, keep_ids: set[str]) -> int:
        """
        Safe replacement helper: after new chunks are successfully upserted,
        remove only old chunk IDs for this `document_id` that are no longer needed.
        """
        existing = self.vector_store.get_by_document(document_id, include_embeddings=False)
        existing_ids = list(existing.get("ids") or [])
        stale_ids = [cid for cid in existing_ids if cid not in keep_ids]
        if not stale_ids:
            return 0
        collection = self.vector_store._ensure_open()  # internal handle within same service layer
        collection.delete(ids=stale_ids)
        logger.info("Removed %d stale chunk(s) for re-indexed document '%s'.", len(stale_ids), document_id)
        return len(stale_ids)

    def process_document(self, document_data: dict[str, Any]) -> DocumentEmbeddingStatus:
        """Run chunking -> embedding -> ChromaDB storage -> SQLite sync for one doc."""
        if not isinstance(document_data, dict):
            raise ValueError("document_data must be a dictionary.")

        document_id = str(document_data.get("document_id") or "").strip()
        if not document_id:
            raise ValueError("document_data is missing required 'document_id'.")

        doc_row = self._get_existing_document(document_id)
        filename = doc_row["original_filename"]
        total_pages = int(document_data.get("total_pages") or doc_row["total_pages"] or 0)
        started = time.perf_counter()

        try:
            # Stage 1: Chunking
            _update_document_fields(
                self.db_path,
                document_id,
                processing_status="chunking",
                error_message=None,
            )
            chunks = chunk_document(
                document_data,
                target_tokens=self.target_tokens,
                overlap_tokens=self.overlap_tokens,
                min_tokens=self.min_tokens,
                max_tokens=self.max_tokens,
                token_counter=self.embedding_service.count_tokens,
            )
            if not chunks:
                raise ValueError("No readable text or table chunks found to embed.")

            _replace_pending_chunk_rows(self.db_path, document_id, chunks)
            _update_document_fields(
                self.db_path,
                document_id,
                total_pages=total_pages,
                chunk_count=len(chunks),
            )

            # Stage 2: Embedding (batched on CPU)
            _update_document_fields(self.db_path, document_id, processing_status="embedding")
            texts = [chunk.text for chunk in chunks]
            vectors = self.embedding_service.encode_documents(texts)

            if len(vectors) != len(chunks):
                raise EmbeddingError(
                    f"Partial embedding result: got {len(vectors)} vectors for {len(chunks)} chunks."
                )

            # Stage 3: Persistent ChromaDB storage (append/upsert ONLY this document)
            _update_document_fields(self.db_path, document_id, processing_status="storing")
            self.vector_store.upsert_chunks(chunks, vectors)

            # Clean up any leftover chunk IDs ONLY after the new upsert succeeded.
            keep_ids = {chunk.chunk_id for chunk in chunks}
            self._remove_stale_chroma_chunks(document_id, keep_ids)

            stored_count = self.vector_store.count_by_document(document_id)
            if stored_count != len(chunks):
                raise VectorStoreError(
                    f"ChromaDB verification failed for '{document_id}': "
                    f"expected {len(chunks)} stored chunks, found {stored_count}."
                )

            # Stage 4: Final SQLite synchronization
            duration_ms = int((time.perf_counter() - started) * 1000)
            peak_ram = _get_process_memory_mb()
            _mark_chunks_status(self.db_path, document_id, "stored")
            _update_document_fields(
                self.db_path,
                document_id,
                processing_status="completed",
                chunk_count=len(chunks),
                stored_embedding_count=stored_count,
                embedding_model=self.embedding_service.model_name,
                embedding_version=self.embedding_service.model_version,
                embedding_duration_ms=duration_ms,
                peak_memory_mb=peak_ram,
                error_message=None,
                processed_at=utc_now_iso(),
            )

            return DocumentEmbeddingStatus(
                document_id=document_id,
                filename=filename,
                processing_status="completed",
                total_pages=total_pages,
                chunk_count=len(chunks),
                stored_embedding_count=stored_count,
                embedding_model=self.embedding_service.model_name,
                embedding_version=self.embedding_service.model_version,
                embedding_duration_ms=duration_ms,
                error_message=None,
            )

        except Exception as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            safe_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Embedding pipeline failed for '%s': %s", document_id, safe_error)
            _mark_chunks_status(self.db_path, document_id, "failed")
            _update_document_fields(
                self.db_path,
                document_id,
                processing_status="failed",
                embedding_duration_ms=duration_ms,
                peak_memory_mb=_get_process_memory_mb(),
                error_message=safe_error,
            )
            raise

    def process_document_from_json(self, json_path: Path) -> DocumentEmbeddingStatus:
        """Load a standardized Phase 2 JSON file and run `process_document()`."""
        import json

        if not json_path.exists():
            raise FileNotFoundError(f"Processed JSON file not found: {json_path.name}")
        with json_path.open("r", encoding="utf-8") as handle:
            document_data = json.load(handle)
        return self.process_document(document_data)
