"""
Purpose: FastAPI endpoints for Phase 4 Hybrid Retrieval.

Reuses the singletons owned by `app/api/storage.py` (`VectorStore` and
`EmbeddingService`) so we NEVER load a second Qwen3 model or ChromaDB client.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.api.storage import get_embedding_service, get_vector_store
from app.config import settings
from app.schemas import RetrievalHealthResponse, RetrievalRequest, RetrievalResponse
from app.services.bm25_retriever import BM25Retriever
from app.services.conversation_service import get_effective_settings, record_request_metric
from app.services.dense_retriever import DenseRetriever
from app.services.reranker_service import RerankerService
from app.services.retrieval_service import RetrievalService, RetrievalUnavailableError

logger = logging.getLogger("pagesage.api.retrieval")

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])

_bm25_retriever: BM25Retriever | None = None
_reranker_service: RerankerService | None = None


def get_reranker_service(force_enabled: bool | None = None) -> RerankerService | None:
    """Return optional lazy RerankerService singleton (never loaded when disabled)."""
    global _reranker_service
    enabled = settings.reranker_enabled if force_enabled is None else force_enabled
    if not enabled:
        return None
    if _reranker_service is None:
        _reranker_service = RerankerService(
            model_name=settings.reranker_model,
            device="cpu",
            batch_size=settings.reranker_batch_size,
            max_length=settings.reranker_max_length,
            timeout_seconds=settings.reranker_timeout,
        )
    return _reranker_service


def get_bm25_retriever() -> BM25Retriever:
    """Return process-wide in-memory BM25 retriever singleton."""
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever(batch_size=settings.bm25_fetch_batch_size)
    return _bm25_retriever


def get_retrieval_service() -> RetrievalService:
    """Build RetrievalService reusing existing Phase 3 singletons + live settings."""
    eff = get_effective_settings(settings.db_path, settings)
    rr_enabled = bool(eff.get("reranker_enabled", settings.reranker_enabled))
    dense = DenseRetriever(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
    )
    return RetrievalService(
        db_path=settings.db_path,
        dense_retriever=dense,
        bm25_retriever=get_bm25_retriever(),
        default_top_k=int(eff.get("retrieval_top_k", settings.retrieval_top_k)),
        default_dense_k=int(eff.get("dense_candidate_k", settings.dense_candidate_k)),
        default_bm25_k=int(eff.get("bm25_candidate_k", settings.bm25_candidate_k)),
        rrf_k=int(eff.get("rrf_k", settings.rrf_k)),
        max_query_chars=settings.retrieval_max_query_chars,
        enable_dense=settings.enable_dense_retrieval,
        enable_bm25=settings.enable_bm25_retrieval,
        enable_hybrid=settings.enable_hybrid_retrieval,
        reranker_service=get_reranker_service(force_enabled=rr_enabled),
        reranker_enabled=rr_enabled,
        reranker_candidate_k=int(eff.get("reranker_candidate_k", settings.reranker_candidate_k)),
    )


def safe_refresh_bm25() -> None:
    """Best-effort BM25 refresh hook called on startup, embed completion, and delete."""
    try:
        count = get_retrieval_service().refresh_bm25_index()
        logger.info("BM25 index synchronized (%d completed chunk(s)).", count)
    except Exception as exc:
        logger.warning("BM25 index refresh skipped/failed (%s).", type(exc).__name__)


@router.post("/search", response_model=RetrievalResponse)
def hybrid_search(request: RetrievalRequest) -> RetrievalResponse:
    """Search eligible completed PDFs using Dense + BM25 + RRF (no LLM generation)."""
    try:
        res = get_retrieval_service().search(
            query=request.query,
            document_ids=request.document_ids,
            subject=request.subject,
            top_k=request.top_k,
            dense_candidate_k=request.dense_candidate_k,
            bm25_candidate_k=request.bm25_candidate_k,
        )
        record_request_metric(
            settings.db_path,
            endpoint="/api/retrieval/search",
            retrieval_mode=res.retrieval_mode,
            reranked=res.reranked,
            retrieval_ms=res.timings_ms.total,
            total_ms=res.timings_ms.total,
            status="degraded" if res.degraded else "success",
        )
        return res
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RetrievalUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Hybrid search failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Retrieval failed. Check server logs.") from exc


@router.get("/health", response_model=RetrievalHealthResponse)
def retrieval_health() -> RetrievalHealthResponse:
    """Return real status of Dense, ChromaDB, and BM25 retrieval components."""
    return get_retrieval_service().get_health()
