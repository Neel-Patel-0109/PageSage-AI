"""
Purpose: Pure, deterministic retrieval evaluation metrics and dataset validator
for PageSage AI (Phase 6, Step 6.1).

Why this module has ZERO FastAPI, ChromaDB, SQLite, or ML dependencies:
Keeping the mathematics pure makes every metric verifiable by hand calculation
and fast unit tests — just like `app/services/rrf_fusion.py`.

Metrics implemented:
- Precision@K:   Fraction of the top K returned chunks that are relevant.
- Recall@K:      Fraction of all known relevant chunks captured in top K.
- MRR:           Average of `1 / rank` of the FIRST relevant chunk.
- nDCG@K:        Ranking quality accounting for graded relevance (`0..3`),
                 where putting a `3` (highly relevant) at rank 1 beats rank 3.
- Hit Rate@K:    `1.0` if at least one relevant chunk appears in top K, else `0.0`.

Important integrity rule:
Queries with NO known relevant chunks (e.g. unanswerable/absent questions) are
flagged with `has_ground_truth=False` and `None` metrics. They are NEVER
silently counted as `0.0` in macro averages!
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


VALID_RELEVANCE_LEVELS = (0, 1, 2, 3)


@dataclass(frozen=True)
class GroundTruthChunk:
    """Single manually reviewed relevance label for a real document chunk."""

    document_id: str
    chunk_id: str
    page_number: int
    relevance: int  # 0=not relevant, 1=partial, 2=relevant, 3=highly relevant


@dataclass(frozen=True)
class EvalQuery:
    """Single reproducible retrieval evaluation query and its ground truth."""

    query_id: str
    query: str
    category: str
    document_filter: tuple[str, ...] = ()
    relevant_chunks: tuple[GroundTruthChunk, ...] = ()
    notes: str = ""

    @property
    def relevance_map(self) -> dict[str, int]:
        """Map `chunk_id -> graded relevance` for metric calculations."""
        return {c.chunk_id: c.relevance for c in self.relevant_chunks}

    @property
    def has_positive_ground_truth(self) -> bool:
        """True if at least one chunk is labeled relevant (`relevance >= 1`)."""
        return any(c.relevance >= 1 for c in self.relevant_chunks)


@dataclass(frozen=True)
class EvalDataset:
    """Validated retrieval evaluation dataset loaded from JSON."""

    name: str
    version: str
    corpus_file: str
    description: str
    queries: tuple[EvalQuery, ...]


@dataclass(frozen=True)
class QueryMetricResult:
    """Per-query metric results (or `has_ground_truth=False` if no positive labels)."""

    query_id: str
    category: str
    k: int
    has_ground_truth: bool
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    ndcg_at_k: float | None = None
    hit_rate_at_k: float | None = None
    first_relevant_rank: int | None = None
    retrieved_ids_top_k: tuple[str, ...] = ()
    relevant_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AggregateMetrics:
    """Macro-averaged retrieval metrics across queries WITH positive ground truth."""

    k: int
    total_queries: int
    evaluated_count: int
    skipped_no_ground_truth: int
    mean_precision_at_k: float | None = None
    mean_recall_at_k: float | None = None
    mrr: float | None = None
    mean_ndcg_at_k: float | None = None
    hit_rate_at_k: float | None = None
    warnings: list[str] = field(default_factory=list)


def _dedupe_preserve_order(retrieved_ids: Sequence[str]) -> list[str]:
    """Keep each chunk ID only at its FIRST rank position so duplicates can't inflate scores."""
    seen: set[str] = set()
    unique: list[str] = []
    for raw_id in retrieved_ids:
        cid = str(raw_id or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        unique.append(cid)
    return unique


def _positive_relevant_ids(
    relevance_map: Mapping[str, int],
    min_relevance: int = 1,
) -> set[str]:
    return {cid for cid, rel in relevance_map.items() if rel >= min_relevance}


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
    *,
    min_relevance: int = 1,
) -> float | None:
    """
    Precision@K = (# relevant chunks in top K) / K.

    Returns `None` if there are no relevant chunks in ground truth.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    relevant = _positive_relevant_ids(relevance_map, min_relevance)
    if not relevant:
        return None
    top = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top if cid in relevant)
    return hits / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
    *,
    min_relevance: int = 1,
) -> float | None:
    """
    Recall@K = (# relevant chunks in top K) / (total known relevant chunks).

    Returns `None` if there are no relevant chunks in ground truth.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    relevant = _positive_relevant_ids(relevance_map, min_relevance)
    if not relevant:
        return None
    top = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for cid in top if cid in relevant)
    return hits / len(relevant)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    *,
    k: int | None = None,
    min_relevance: int = 1,
) -> float | None:
    """
    Reciprocal Rank = `1 / rank` of the FIRST relevant chunk (1-based).

    Returns `0.0` if ground truth exists but none appeared within `k`.
    Returns `None` if there are no relevant chunks in ground truth.
    """
    if k is not None and k < 1:
        raise ValueError("k must be >= 1.")
    relevant = _positive_relevant_ids(relevance_map, min_relevance)
    if not relevant:
        return None
    ordered = _dedupe_preserve_order(retrieved_ids)
    if k is not None:
        ordered = ordered[:k]
    for rank, cid in enumerate(ordered, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
    *,
    min_relevance: int = 1,
) -> float | None:
    """
    Hit Rate@K = `1.0` if at least one relevant chunk is in top K, else `0.0`.

    Returns `None` if there are no relevant chunks in ground truth.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    relevant = _positive_relevant_ids(relevance_map, min_relevance)
    if not relevant:
        return None
    top = _dedupe_preserve_order(retrieved_ids)[:k]
    return 1.0 if any(cid in relevant for cid in top) else 0.0


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
) -> float:
    """
    Discounted Cumulative Gain using standard exponential gain:

        DCG@K = sum_{i=1..K} (2^rel_i - 1) / log2(i + 1)

    Exponential gain (`2^rel - 1`) gives grade 3 gain=7, grade 2 gain=3,
    grade 1 gain=1, grade 0 gain=0 — strongly rewarding the best evidence first.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    top = _dedupe_preserve_order(retrieved_ids)[:k]
    score = 0.0
    for rank, cid in enumerate(top, start=1):
        rel = max(0, int(relevance_map.get(cid, 0)))
        if rel > 0:
            score += ((2 ** rel) - 1) / math.log2(rank + 1)
    return score


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
) -> float | None:
    """
    Normalized DCG@K = DCG@K / IDCG@K, where IDCG@K is the best possible DCG@K
    achieved by sorting all known ground-truth relevance grades descending.

    Returns `None` if no chunk has relevance > 0 (IDCG == 0).
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    positive_grades = sorted((int(r) for r in relevance_map.values() if int(r) > 0), reverse=True)[:k]
    if not positive_grades:
        return None
    idcg = sum(((2 ** rel) - 1) / math.log2(rank + 1) for rank, rel in enumerate(positive_grades, start=1))
    if idcg <= 0.0:
        return None
    return dcg_at_k(retrieved_ids, relevance_map, k) / idcg


def evaluate_single_query(
    *,
    query_id: str,
    category: str,
    retrieved_ids: Sequence[str],
    relevance_map: Mapping[str, int],
    k: int,
    min_relevance: int = 1,
) -> QueryMetricResult:
    """Compute all 5 metrics for one query, handling absent ground truth honestly."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    deduped_top = tuple(_dedupe_preserve_order(retrieved_ids)[:k])
    relevant = sorted(_positive_relevant_ids(relevance_map, min_relevance))
    if not relevant:
        return QueryMetricResult(
            query_id=query_id,
            category=category,
            k=k,
            has_ground_truth=False,
            retrieved_ids_top_k=deduped_top,
            relevant_ids=(),
        )

    rel_set = set(relevant)
    first_rank: int | None = None
    for rank, cid in enumerate(deduped_top, start=1):
        if cid in rel_set:
            first_rank = rank
            break

    return QueryMetricResult(
        query_id=query_id,
        category=category,
        k=k,
        has_ground_truth=True,
        precision_at_k=precision_at_k(deduped_top, relevance_map, k, min_relevance=min_relevance),
        recall_at_k=recall_at_k(deduped_top, relevance_map, k, min_relevance=min_relevance),
        reciprocal_rank=reciprocal_rank(deduped_top, relevance_map, k=k, min_relevance=min_relevance),
        ndcg_at_k=ndcg_at_k(deduped_top, relevance_map, k),
        hit_rate_at_k=hit_rate_at_k(deduped_top, relevance_map, k, min_relevance=min_relevance),
        first_relevant_rank=first_rank,
        retrieved_ids_top_k=deduped_top,
        relevant_ids=tuple(relevant),
    )


def aggregate_metrics(results: Sequence[QueryMetricResult], *, k: int) -> AggregateMetrics:
    """Macro-average metrics across queries that actually have positive ground truth."""
    scored = [r for r in results if r.has_ground_truth]
    skipped = len(results) - len(scored)
    warnings: list[str] = []
    if skipped > 0:
        warnings.append(
            f"Excluded {skipped} query/queries with no positive ground-truth chunks from averages."
        )
    if not scored:
        return AggregateMetrics(
            k=k,
            total_queries=len(results),
            evaluated_count=0,
            skipped_no_ground_truth=skipped,
            warnings=warnings,
        )

    n = len(scored)
    return AggregateMetrics(
        k=k,
        total_queries=len(results),
        evaluated_count=n,
        skipped_no_ground_truth=skipped,
        mean_precision_at_k=sum(r.precision_at_k or 0.0 for r in scored) / n,
        mean_recall_at_k=sum(r.recall_at_k or 0.0 for r in scored) / n,
        mrr=sum(r.reciprocal_rank or 0.0 for r in scored) / n,
        mean_ndcg_at_k=sum(r.ndcg_at_k or 0.0 for r in scored) / n,
        hit_rate_at_k=sum(r.hit_rate_at_k or 0.0 for r in scored) / n,
        warnings=warnings,
    )


def validate_dataset_dict(raw: dict[str, Any]) -> EvalDataset:
    """Validate an evaluation dataset dictionary and raise `ValueError` on any error."""
    if not isinstance(raw, dict):
        raise ValueError("Evaluation dataset root must be a JSON object.")

    queries_raw = raw.get("queries")
    if not isinstance(queries_raw, list) or not queries_raw:
        raise ValueError("Dataset 'queries' must be a non-empty list.")

    seen_query_ids: set[str] = set()
    parsed_queries: list[EvalQuery] = []

    for idx, q in enumerate(queries_raw):
        if not isinstance(q, dict):
            raise ValueError(f"Query at index {idx} must be an object.")
        qid = str(q.get("query_id") or "").strip()
        if not qid:
            raise ValueError(f"Query at index {idx} is missing 'query_id'.")
        if qid in seen_query_ids:
            raise ValueError(f"Duplicate query_id detected: '{qid}'.")
        seen_query_ids.add(qid)

        query_text = str(q.get("query") or "").strip()
        if not query_text:
            raise ValueError(f"Query '{qid}' has empty 'query' text.")

        category = str(q.get("category") or "general").strip() or "general"

        doc_filter_raw = q.get("document_filter", [])
        if doc_filter_raw is None:
            doc_filter_raw = []
        if not isinstance(doc_filter_raw, list):
            raise ValueError(f"Query '{qid}' field 'document_filter' must be a list.")
        doc_filter = tuple(str(d).strip() for d in doc_filter_raw if str(d).strip())

        rel_raw = q.get("relevant_chunks", [])
        if not isinstance(rel_raw, list):
            raise ValueError(f"Query '{qid}' field 'relevant_chunks' must be a list.")

        seen_chunks: set[str] = set()
        parsed_rel: list[GroundTruthChunk] = []
        for c_idx, c in enumerate(rel_raw):
            if not isinstance(c, dict):
                raise ValueError(f"Query '{qid}' relevant_chunks[{c_idx}] must be an object.")
            doc_id = str(c.get("document_id") or "").strip()
            chunk_id = str(c.get("chunk_id") or "").strip()
            if not doc_id or not chunk_id:
                raise ValueError(
                    f"Query '{qid}' relevant_chunks[{c_idx}] requires non-empty 'document_id' and 'chunk_id'."
                )
            if chunk_id in seen_chunks:
                raise ValueError(f"Query '{qid}' lists duplicate chunk_id '{chunk_id}'.")
            seen_chunks.add(chunk_id)

            page_number = c.get("page_number")
            if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
                raise ValueError(
                    f"Query '{qid}' chunk '{chunk_id}' requires integer page_number >= 1."
                )

            relevance = c.get("relevance")
            if (
                not isinstance(relevance, int)
                or isinstance(relevance, bool)
                or relevance not in VALID_RELEVANCE_LEVELS
            ):
                raise ValueError(
                    f"Query '{qid}' chunk '{chunk_id}' relevance must be an integer in {VALID_RELEVANCE_LEVELS}."
                )

            parsed_rel.append(
                GroundTruthChunk(
                    document_id=doc_id,
                    chunk_id=chunk_id,
                    page_number=page_number,
                    relevance=relevance,
                )
            )

        parsed_queries.append(
            EvalQuery(
                query_id=qid,
                query=query_text,
                category=category,
                document_filter=doc_filter,
                relevant_chunks=tuple(parsed_rel),
                notes=str(q.get("notes") or "").strip(),
            )
        )

    return EvalDataset(
        name=str(raw.get("name") or "pagesage_eval").strip(),
        version=str(raw.get("version") or "1.0").strip(),
        corpus_file=str(raw.get("corpus_file") or "").strip(),
        description=str(raw.get("description") or "").strip(),
        queries=tuple(parsed_queries),
    )


def load_and_validate_dataset(path: str | Path) -> EvalDataset:
    """Read a JSON evaluation dataset from disk and validate its schema strictly."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {file_path}")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return validate_dataset_dict(raw)
