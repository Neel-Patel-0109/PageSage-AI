"""
Purpose: Dense semantic retriever for PageSage AI (Phase 4).

Reuses the EXISTING `EmbeddingService` (Qwen/Qwen3-Embedding-0.6B with
`prompt_name="query"`) and the EXISTING persistent `VectorStore`
(`pagesage_documents` collection, cosine distance).

Never loads a second model, never creates a second collection, and never
returns raw embedding vectors in search results.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Sequence

from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.rrf_fusion import RankedCandidate
from app.services.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger("pagesage.dense_retriever")


@dataclass(frozen=True)
class DenseSearchResult:
    """Ranked dense candidates paired with real measured stage timings."""

    candidates: list[RankedCandidate]
    query_embedding_ms: float
    dense_search_ms: float


class DenseRetriever:
    """Semantic similarity search over persistent ChromaDB using Qwen3 embeddings."""

    def __init__(self, *, embedding_service: EmbeddingService, vector_store: VectorStore) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[str] | None = None,
        subject: str | None = None,
    ) -> DenseSearchResult:
        """
        Embed `query` using `prompt_name="query"` and query ChromaDB for the
        closest `top_k` chunks (cosine distance: smaller = closer).
        """
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        # Explicit empty document filter -> return immediately without embedding cost
        if document_ids is not None:
            clean_ids = [str(d).strip() for d in document_ids if str(d).strip()]
            if not clean_ids:
                return DenseSearchResult(candidates=[], query_embedding_ms=0.0, dense_search_ms=0.0)
        else:
            clean_ids = None

        # Short-circuit if ChromaDB collection is completely empty (avoid loading 1.2 GB model needlessly)
        try:
            if self.vector_store.count_total() == 0:
                return DenseSearchResult(candidates=[], query_embedding_ms=0.0, dense_search_ms=0.0)
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB unavailable during dense search: {type(exc).__name__}") from exc

        # 1. Generate query embedding (reuses singleton model with prompt_name="query")
        t_emb_start = time.perf_counter()
        try:
            query_vector = self.embedding_service.encode_query(clean_query)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Query embedding failed: {type(exc).__name__}") from exc
        embed_ms = round((time.perf_counter() - t_emb_start) * 1000, 2)

        # 2. Query existing persistent ChromaDB collection (no embeddings returned)
        t_db_start = time.perf_counter()
        try:
            raw = self.vector_store.query_by_vector(
                query_vector,
                n_results=top_k,
                document_ids=clean_ids,
                subject=subject,
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {type(exc).__name__}") from exc
        search_ms = round((time.perf_counter() - t_db_start) * 1000, 2)

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        candidates: list[RankedCandidate] = []
        for idx, chunk_id in enumerate(ids):
            meta = dict(metas[idx]) if idx < len(metas) and metas[idx] else {}
            text = str(docs[idx]) if idx < len(docs) and docs[idx] is not None else ""
            raw_dist = float(distances[idx]) if idx < len(distances) and distances[idx] is not None else None
            doc_id = str(meta.get("document_id") or "")
            page_number = int(meta.get("page_number") or 0)
            candidates.append(
                RankedCandidate(
                    chunk_id=str(chunk_id),
                    document_id=doc_id,
                    filename=str(meta.get("filename") or f"{doc_id}.pdf"),
                    text=text,
                    page_number=page_number,
                    page_range=str(meta.get("page_range") or str(page_number)),
                    chunk_index=int(meta.get("chunk_index") or 0),
                    section_heading=str(meta.get("section_heading") or ""),
                    content_type=str(meta.get("content_type") or "text"),
                    extraction_method=str(meta.get("extraction_method") or "unknown"),
                    subject=str(meta.get("subject") or ""),
                    embedding_model=str(meta["embedding_model"]) if meta.get("embedding_model") else None,
                    rank=idx + 1,
                    raw_score=round(raw_dist, 6) if raw_dist is not None else None,
                )
            )

        return DenseSearchResult(
            candidates=candidates,
            query_embedding_ms=embed_ms,
            dense_search_ms=search_ms,
        )
