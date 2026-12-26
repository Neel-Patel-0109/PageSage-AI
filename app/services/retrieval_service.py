"""
Purpose: Hybrid retrieval orchestration service for PageSage AI (Phase 4).

Coordinates:
  1. Query validation (non-empty, length cap, safe document_ids).
  2. Eligibility check via SQLite: ONLY `processing_status = 'completed'`
     documents participate in normal retrieval.
  3. Dense semantic retrieval (reuses `EmbeddingService` + ChromaDB).
  4. BM25 keyword retrieval (thread-safe in-memory `BM25Plus` over ChromaDB).
  5. Equal-weight Reciprocal Rank Fusion (`rrf_fusion.py`).
  6. Actual per-stage timing measurements (`timings_ms`).
  7. Honest failure reporting: NEVER labels dense-only or BM25-only as `"hybrid"`.

Phase 4 strictly returns ranked source chunks — NO LLM / Ollama answer generation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

from app.database import get_connection
from app.schemas import (
    RetrievalCounts,
    RetrievalHealthResponse,
    RetrievalResponse,
    RetrievalTimings,
    RetrievedChunk,
)
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.reranker_service import RerankerService
from app.services.rrf_fusion import RankedCandidate, fuse_with_rrf

logger = logging.getLogger("pagesage.retrieval_service")


class RetrievalUnavailableError(RuntimeError):
    """Raised when no retrieval backend can serve a query (API returns HTTP 503)."""


class RetrievalService:
    """Orchestrates Dense + BM25 + RRF hybrid search across eligible PDFs."""

    def __init__(
        self,
        *,
        db_path: Path,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        default_top_k: int = 8,
        default_dense_k: int = 20,
        default_bm25_k: int = 20,
        rrf_k: int = 60,
        max_query_chars: int = 1000,
        enable_dense: bool = True,
        enable_bm25: bool = True,
        enable_hybrid: bool = True,
        reranker_service: RerankerService | None = None,
        reranker_enabled: bool = False,
        reranker_candidate_k: int = 10,
    ) -> None:
        self.db_path = Path(db_path)
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.default_top_k = max(1, int(default_top_k))
        self.default_dense_k = max(1, int(default_dense_k))
        self.default_bm25_k = max(1, int(default_bm25_k))
        self.rrf_k = max(1, int(rrf_k))
        self.max_query_chars = max(50, int(max_query_chars))
        self.enable_dense = bool(enable_dense)
        self.enable_bm25 = bool(enable_bm25)
        self.enable_hybrid = bool(enable_hybrid)
        self.reranker_service = reranker_service
        self.reranker_enabled = bool(reranker_enabled)
        self.reranker_candidate_k = max(1, int(reranker_candidate_k))

    def _get_completed_doc_ids(self) -> list[str]:
        """Return sorted IDs of documents whose processing_status is `'completed'`."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT document_id FROM documents WHERE processing_status = 'completed' ORDER BY document_id"
            ).fetchall()
        return [str(r["document_id"]) for r in rows]

    def _resolve_eligible_docs(
        self,
        requested_ids: Sequence[str] | None,
    ) -> tuple[list[str], list[str]]:
        """
        Validate optional requested `document_ids` against SQLite.

        - Unknown IDs raise `LookupError` (API returns HTTP 404).
        - Non-completed IDs are excluded with an honest warning.
        """
        warnings: list[str] = []
        completed_ids = self._get_completed_doc_ids()
        completed_set = set(completed_ids)

        if requested_ids is None:
            return completed_ids, warnings

        clean_req = []
        seen: set[str] = set()
        for raw_id in requested_ids:
            doc_id = str(raw_id or "").strip()
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                clean_req.append(doc_id)

        if not clean_req:
            return completed_ids, warnings

        with get_connection(self.db_path) as conn:
            placeholders = ",".join("?" for _ in clean_req)
            rows = conn.execute(
                f"SELECT document_id, processing_status FROM documents WHERE document_id IN ({placeholders})",
                clean_req,
            ).fetchall()
        existing_map = {str(r["document_id"]): str(r["processing_status"]) for r in rows}

        missing = [doc_id for doc_id in clean_req if doc_id not in existing_map]
        if missing:
            raise LookupError(f"Requested document(s) not found: {', '.join(missing)}.")

        eligible: list[str] = []
        for doc_id in clean_req:
            if doc_id in completed_set:
                eligible.append(doc_id)
            else:
                warnings.append(
                    f"Excluded '{doc_id}' (status='{existing_map[doc_id]}'); only completed documents are searchable."
                )
        return eligible, warnings

    def refresh_bm25_index(self) -> int:
        """
        Rebuild the in-memory BM25 index from ChromaDB using ONLY `'completed'`
        documents registered in SQLite.
        """
        completed_ids = self._get_completed_doc_ids()
        return self.bm25_retriever.rebuild_from_vector_store(
            self.dense_retriever.vector_store,
            eligible_document_ids=completed_ids,
        )

    def search(
        self,
        *,
        query: str,
        document_ids: Sequence[str] | None = None,
        subject: str | None = None,
        top_k: int | None = None,
        dense_candidate_k: int | None = None,
        bm25_candidate_k: int | None = None,
    ) -> RetrievalResponse:
        """Run validated hybrid retrieval (Dense + BM25 + RRF) with real timings."""
        t_total_start = time.perf_counter()

        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if len(clean_query) > self.max_query_chars:
            raise ValueError(f"Query exceeds maximum length of {self.max_query_chars} characters.")

        final_k = int(top_k if top_k is not None else self.default_top_k)
        dense_k = int(dense_candidate_k if dense_candidate_k is not None else self.default_dense_k)
        bm25_k = int(bm25_candidate_k if bm25_candidate_k is not None else self.default_bm25_k)
        if final_k < 1 or dense_k < 1 or bm25_k < 1:
            raise ValueError("top_k, dense_candidate_k, and bm25_candidate_k must all be >= 1.")

        subject_clean = subject.strip() if (subject and subject.strip()) else None
        eligible_ids, warnings = self._resolve_eligible_docs(document_ids)

        filters = {
            "document_ids": list(document_ids) if document_ids else None,
            "subject": subject_clean,
        }

        if not eligible_ids:
            warnings.append("No completed documents are currently indexed for retrieval.")
            return RetrievalResponse(
                success=True,
                retrieval_mode="none",
                degraded=False,
                query=clean_query,
                filters=filters,
                results=[],
                result_counts=RetrievalCounts(eligible_documents=0, dense=0, bm25=0, fused=0),
                timings_ms=RetrievalTimings(total=round((time.perf_counter() - t_total_start) * 1000, 2)),
                warnings=warnings,
            )

        use_dense = self.enable_dense
        use_bm25 = self.enable_bm25
        if not self.enable_hybrid:
            if use_dense and use_bm25:
                use_bm25 = False

        dense_candidates: list[RankedCandidate] = []
        bm25_candidates: list[RankedCandidate] = []
        dense_ok = False
        bm25_ok = False
        q_embed_ms: float | None = None
        dense_search_ms: float | None = None
        bm25_search_ms: float | None = None

        # 1. Dense semantic retrieval
        if use_dense:
            try:
                dense_res = self.dense_retriever.search(
                    clean_query,
                    top_k=dense_k,
                    document_ids=eligible_ids,
                    subject=subject_clean,
                )
                dense_candidates = dense_res.candidates
                q_embed_ms = dense_res.query_embedding_ms
                dense_search_ms = dense_res.dense_search_ms
                dense_ok = True
            except Exception as exc:
                logger.exception("Dense retrieval failed: %s", type(exc).__name__)
                warnings.append(f"Dense retrieval unavailable ({type(exc).__name__}).")

        # 2. BM25 keyword retrieval (lazy rebuild once if never initialized)
        if use_bm25:
            try:
                if not self.bm25_retriever.is_ready:
                    self.refresh_bm25_index()
                t_bm25_start = time.perf_counter()
                bm25_candidates = self.bm25_retriever.search(
                    clean_query,
                    top_k=bm25_k,
                    document_ids=eligible_ids,
                    subject=subject_clean,
                )
                bm25_search_ms = round((time.perf_counter() - t_bm25_start) * 1000, 2)
                bm25_ok = True
            except Exception as exc:
                logger.exception("BM25 retrieval failed: %s", type(exc).__name__)
                warnings.append(f"BM25 retrieval unavailable ({type(exc).__name__}).")

        if not dense_ok and not bm25_ok:
            raise RetrievalUnavailableError(
                "Both dense and BM25 retrieval failed. " + " ".join(warnings)
            )

        # 3. Reciprocal Rank Fusion & honest mode labeling
        t_fuse_start = time.perf_counter()
        use_reranker = self.reranker_enabled and self.reranker_service is not None
        fusion_top_k = max(final_k, self.reranker_candidate_k) if use_reranker else final_k
        if dense_ok and bm25_ok:
            mode = "hybrid"
            degraded = False
            fused_results: list[RetrievedChunk] = fuse_with_rrf(
                dense_results=dense_candidates,
                bm25_results=bm25_candidates,
                top_k=fusion_top_k,
                rrf_k=self.rrf_k,
            )
        elif dense_ok:
            mode = "dense_only"
            degraded = use_bm25
            fused_results = fuse_with_rrf(
                dense_results=dense_candidates,
                bm25_results=[],
                top_k=fusion_top_k,
                rrf_k=self.rrf_k,
            )
        else:
            mode = "bm25_only"
            degraded = use_dense
            fused_results = fuse_with_rrf(
                dense_results=[],
                bm25_results=bm25_candidates,
                top_k=fusion_top_k,
                rrf_k=self.rrf_k,
            )
        fusion_ms = round((time.perf_counter() - t_fuse_start) * 1000, 2)

        # Preserve original RRF rank explicitly before optional reranking
        fused_results = [c.model_copy(update={"rrf_rank": c.final_rank}) for c in fused_results]
        fused_count = len(fused_results)

        # 4. Optional reranking (never lies if skipped or failed)
        reranked = False
        reranker_model_used: str | None = None
        reranking_ms: float | None = None
        reranked_count = 0
        final_results = fused_results[:final_k]

        if use_reranker and fused_results:
            try:
                assert self.reranker_service is not None
                rr_out = self.reranker_service.rerank(
                    clean_query,
                    fused_results,
                    top_k=final_k,
                )
                final_results = rr_out.chunks
                reranked = True
                reranker_model_used = rr_out.model_name
                reranking_ms = rr_out.reranking_ms
                reranked_count = rr_out.candidates_scored
            except Exception as exc:
                logger.warning("Optional reranker failed; falling back to RRF order: %s", type(exc).__name__)
                warnings.append(
                    f"Reranking skipped/failed ({type(exc).__name__}); returned original RRF ranking."
                )
                degraded = True
                final_results = fused_results[:final_k]

        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)

        return RetrievalResponse(
            success=True,
            retrieval_mode=mode,
            degraded=degraded,
            reranked=reranked,
            reranker_model=reranker_model_used,
            query=clean_query,
            filters=filters,
            results=final_results,
            result_counts=RetrievalCounts(
                eligible_documents=len(eligible_ids),
                dense=len(dense_candidates),
                bm25=len(bm25_candidates),
                fused=fused_count,
                reranked=reranked_count,
            ),
            timings_ms=RetrievalTimings(
                query_embedding=q_embed_ms,
                dense_search=dense_search_ms,
                bm25_search=bm25_search_ms,
                fusion=fusion_ms,
                reranking=reranking_ms,
                total=total_ms,
            ),
            warnings=warnings,
        )

    def get_health(self) -> RetrievalHealthResponse:
        """Report verified live status of ChromaDB, embedding model, and BM25 index."""
        warnings: list[str] = []
        chroma_ok = False
        chroma_count = 0
        try:
            chroma_count = self.dense_retriever.vector_store.count_total()
            chroma_ok = True
        except Exception as exc:
            warnings.append(f"ChromaDB unavailable ({type(exc).__name__}).")

        bm25_health = self.bm25_retriever.get_health()
        bm25_ready = bool(bm25_health["ready"])
        bm25_count = int(bm25_health["chunk_count"])

        # Compare BM25 against eligible completed chunks in ChromaDB
        eligible_ids = []
        try:
            eligible_ids = self._get_completed_doc_ids()
        except Exception as exc:
            warnings.append(f"SQLite check failed ({type(exc).__name__}).")

        expected_completed_chunks = 0
        if chroma_ok and eligible_ids:
            try:
                expected_completed_chunks = sum(
                    self.dense_retriever.vector_store.count_by_document(doc_id)
                    for doc_id in eligible_ids
                )
            except Exception:
                expected_completed_chunks = chroma_count

        is_consistent = bm25_ready and (bm25_count == expected_completed_chunks)
        if bm25_ready and not is_consistent:
            warnings.append(
                f"BM25 index ({bm25_count} chunks) differs from completed ChromaDB chunks ({expected_completed_chunks})."
            )

        emb = self.dense_retriever.embedding_service
        rr = self.reranker_service
        return RetrievalHealthResponse(
            dense_available=chroma_ok,
            embedding_model_loaded=emb.is_loaded,
            embedding_model_name=emb.model_name,
            chroma_available=chroma_ok,
            chroma_collection=self.dense_retriever.vector_store.collection_name,
            chroma_chunk_count=chroma_count,
            bm25_ready=bm25_ready,
            bm25_chunk_count=bm25_count,
            bm25_last_refreshed_at=bm25_health["last_refreshed_at"],
            is_consistent=is_consistent,
            reranker_enabled=self.reranker_enabled,
            reranker_loaded=rr.is_loaded if rr is not None else False,
            reranker_model_name=rr.model_name if rr is not None else None,
            warnings=warnings,
        )
