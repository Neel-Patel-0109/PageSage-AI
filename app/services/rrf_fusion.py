"""
Purpose: Pure Reciprocal Rank Fusion (RRF) ranking combiner for PageSage AI (Phase 4).

This module has ZERO dependencies on FastAPI, ChromaDB, SQLite, or ML models so
its mathematics can be tested cleanly with hand-calculated examples.

Why RRF exists:
Dense semantic search produces cosine distances (smaller = closer, e.g. 0.12),
while BM25 produces unbounded keyword scores (larger = better, e.g. 8.2).
Adding those raw scores together is mathematically meaningless.
RRF solves this by combining ONLY each chunk's 1-based rank position:

    RRF(d) = sum over rankings r of  1 / (k + rank_r(d))

where `k` is a smoothing constant (default 60) that keeps rank-1 results from
overwhelming everything else while rewarding chunks that rank well in BOTH lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from app.schemas import RetrievedChunk


@dataclass(frozen=True)
class RankedCandidate:
    """
    Lightweight normalized candidate returned by either Dense or BM25 retrieval.

    Carries source metadata plus the retriever's own raw score/distance so RRF
    can preserve everything accurately without altering raw scores.
    """

    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_number: int
    page_range: str = ""
    chunk_index: int = 0
    section_heading: str = ""
    content_type: str = "text"
    extraction_method: str = "unknown"
    subject: str = ""
    embedding_model: str | None = None
    rank: int = 0  # 1-based position assigned by the source retriever
    raw_score: float | None = None  # dense_distance OR bm25_score


def _deduplicate_ranking(candidates: Sequence[RankedCandidate]) -> list[RankedCandidate]:
    """
    Keep only the first occurrence of each `chunk_id` within a single ranking list
    and assign clean sequential 1-based ranks.
    """
    seen: set[str] = set()
    unique: list[RankedCandidate] = []
    for cand in candidates:
        cid = str(cand.chunk_id or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        unique.append(cand)
    return unique


def fuse_with_rrf(
    *,
    dense_results: Sequence[RankedCandidate],
    bm25_results: Sequence[RankedCandidate],
    top_k: int = 8,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Merge Dense and BM25 ranked candidate lists using equal-weight RRF.

    Parameters
    ----------
    dense_results : Sequence[RankedCandidate]
        Ordered list from dense semantic search (best match first).
    bm25_results : Sequence[RankedCandidate]
        Ordered list from BM25 keyword search (best match first).
    top_k : int
        Maximum number of final fused chunks to return (must be >= 1).
    rrf_k : int
        Standard RRF smoothing constant (default 60; must be >= 1).

    Returns
    -------
    list[RetrievedChunk]
        Deduplicated chunks sorted by:
          1. descending `rrf_score`
          2. ascending best single rank (dense or BM25)
          3. ascending `chunk_id` (deterministic tie-breaker)
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")

    clean_dense = _deduplicate_ranking(dense_results)
    clean_bm25 = _deduplicate_ranking(bm25_results)
    if not clean_dense and not clean_bm25:
        return []

    merged: dict[str, dict[str, Any]] = {}

    def _ensure_entry(cand: RankedCandidate) -> dict[str, Any]:
        if cand.chunk_id not in merged:
            merged[cand.chunk_id] = {
                "candidate": cand,
                "dense_rank": None,
                "bm25_rank": None,
                "dense_distance": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            }
        return merged[cand.chunk_id]

    for pos, cand in enumerate(clean_dense, start=1):
        entry = _ensure_entry(cand)
        entry["dense_rank"] = pos
        entry["dense_distance"] = cand.raw_score
        entry["rrf_score"] += 1.0 / (rrf_k + pos)

    for pos, cand in enumerate(clean_bm25, start=1):
        entry = _ensure_entry(cand)
        # Prefer metadata already attached by dense if present; both share the same Chroma source.
        entry["bm25_rank"] = pos
        entry["bm25_score"] = cand.raw_score
        entry["rrf_score"] += 1.0 / (rrf_k + pos)

    def _sort_key(item: dict[str, Any]) -> tuple[float, int, str]:
        ranks = [r for r in (item["dense_rank"], item["bm25_rank"]) if r is not None]
        best_rank = min(ranks) if ranks else 10**9
        # Round slightly only for sorting? No — sort on exact float, round on display!
        return (-item["rrf_score"], best_rank, item["candidate"].chunk_id)

    ordered = sorted(merged.values(), key=_sort_key)[:top_k]

    final_results: list[RetrievedChunk] = []
    for final_rank, item in enumerate(ordered, start=1):
        cand = item["candidate"]
        final_results.append(
            RetrievedChunk(
                final_rank=final_rank,
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                filename=cand.filename,
                text=cand.text,
                page_number=cand.page_number,
                page_range=cand.page_range or str(cand.page_number),
                chunk_index=cand.chunk_index,
                section_heading=cand.section_heading,
                content_type=cand.content_type,
                extraction_method=cand.extraction_method,
                subject=cand.subject,
                embedding_model=cand.embedding_model,
                dense_rank=item["dense_rank"],
                bm25_rank=item["bm25_rank"],
                dense_distance=item["dense_distance"],
                bm25_score=item["bm25_score"],
                rrf_score=round(item["rrf_score"], 8),
            )
        )
    return final_results
