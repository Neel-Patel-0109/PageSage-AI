"""
Purpose: Unit tests for Phase 6 Step 6.1 retrieval evaluation metrics, dataset
validation, and real chunk-ID traceability against `app/services/chunker.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.services.chunker import chunk_document
from app.services.retrieval_metrics import (
    aggregate_metrics,
    dcg_at_k,
    evaluate_single_query,
    hit_rate_at_k,
    load_and_validate_dataset,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    validate_dataset_dict,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DATA_DIR = PROJECT_ROOT / "eval_data"


def test_binary_metrics_hand_calculated():
    # Retrieved order: [miss, rel_A, miss, rel_B]
    retrieved = ["x1", "a", "x2", "b"]
    rel_map = {"a": 2, "b": 3, "c": 1}  # 3 total positive relevant chunks

    # At K=3 -> hits = {a} (1 hit out of 3 returned, 1 out of 3 relevant, first hit at rank 2)
    assert math.isclose(precision_at_k(retrieved, rel_map, 3), 1 / 3)
    assert math.isclose(recall_at_k(retrieved, rel_map, 3), 1 / 3)
    assert math.isclose(reciprocal_rank(retrieved, rel_map, k=3), 0.5)
    assert hit_rate_at_k(retrieved, rel_map, 3) == 1.0

    # At K=1 -> no hits
    assert precision_at_k(retrieved, rel_map, 1) == 0.0
    assert recall_at_k(retrieved, rel_map, 1) == 0.0
    assert reciprocal_rank(retrieved, rel_map, k=1) == 0.0
    assert hit_rate_at_k(retrieved, rel_map, 1) == 0.0


def test_ndcg_at_k_graded_relevance_hand_calculated():
    rel_map = {"best": 3, "ok": 1, "bad": 0}
    # Ideal order at K=2: [best(3), ok(1)] -> IDCG = 7/log2(2) + 1/log2(3)
    idcg = (7.0 / math.log2(2)) + (1.0 / math.log2(3))

    # Perfect ranking -> nDCG == 1.0
    assert math.isclose(ndcg_at_k(["best", "ok"], rel_map, 2), 1.0)

    # Swapped ranking: [ok(1), best(3)] -> DCG = 1/1 + 7/log2(3)
    expected_dcg = (1.0 / math.log2(2)) + (7.0 / math.log2(3))
    assert math.isclose(dcg_at_k(["ok", "best"], rel_map, 2), expected_dcg)
    assert math.isclose(ndcg_at_k(["ok", "best"], rel_map, 2), expected_dcg / idcg)
    assert ndcg_at_k(["ok", "best"], rel_map, 2) < 1.0


def test_duplicate_retrieved_ids_not_double_counted():
    retrieved = ["a", "a", "a"]
    rel_map = {"a": 3, "b": 2}
    # Deduped list is just ["a"] -> 1 hit (not 3!)
    assert math.isclose(precision_at_k(retrieved, rel_map, 3), 1 / 3)
    assert math.isclose(recall_at_k(retrieved, rel_map, 3), 0.5)


def test_missing_ground_truth_excluded_from_averages():
    q1 = evaluate_single_query(
        query_id="Q1",
        category="factual",
        retrieved_ids=["a", "x"],
        relevance_map={"a": 3},
        k=2,
    )
    q_absent = evaluate_single_query(
        query_id="Q2",
        category="absent",
        retrieved_ids=["x", "y"],
        relevance_map={},
        k=2,
    )
    assert q1.has_ground_truth is True
    assert q_absent.has_ground_truth is False
    assert q_absent.precision_at_k is None
    assert q_absent.recall_at_k is None
    assert q_absent.reciprocal_rank is None
    assert q_absent.ndcg_at_k is None
    assert q_absent.hit_rate_at_k is None

    agg = aggregate_metrics([q1, q_absent], k=2)
    assert agg.total_queries == 2
    assert agg.evaluated_count == 1
    assert agg.skipped_no_ground_truth == 1
    assert math.isclose(agg.mean_precision_at_k, 0.5)
    assert math.isclose(agg.mean_recall_at_k, 1.0)
    assert math.isclose(agg.mrr, 1.0)
    assert math.isclose(agg.mean_ndcg_at_k, 1.0)
    assert math.isclose(agg.hit_rate_at_k, 1.0)
    assert agg.warnings


def test_dataset_validator_catches_invalid_entries():
    with pytest.raises(ValueError, match="Duplicate query_id"):
        validate_dataset_dict(
            {
                "queries": [
                    {"query_id": "Q1", "query": "a", "relevant_chunks": []},
                    {"query_id": "Q1", "query": "b", "relevant_chunks": []},
                ]
            }
        )

    with pytest.raises(ValueError, match="relevance must be an integer"):
        validate_dataset_dict(
            {
                "queries": [
                    {
                        "query_id": "Q1",
                        "query": "test",
                        "relevant_chunks": [
                            {"document_id": "d1", "chunk_id": "c1", "page_number": 1, "relevance": 5}
                        ],
                    }
                ]
            }
        )

    with pytest.raises(ValueError, match="page_number >= 1"):
        validate_dataset_dict(
            {
                "queries": [
                    {
                        "query_id": "Q1",
                        "query": "test",
                        "relevant_chunks": [
                            {"document_id": "d1", "chunk_id": "c1", "page_number": 0, "relevance": 2}
                        ],
                    }
                ]
            }
        )


def test_eval_dataset_chunk_ids_match_real_chunker():
    """
    Guarantee zero invented IDs: chunk the real fixture corpus with `chunk_document()`
    and confirm EVERY ground-truth document_id, chunk_id, and page_number matches.
    """
    dataset = load_and_validate_dataset(EVAL_DATA_DIR / "retrieval_eval_dataset.json")
    corpus_raw = json.loads((EVAL_DATA_DIR / "eval_corpus.json").read_text(encoding="utf-8"))

    valid_chunks: dict[str, tuple[str, int]] = {}
    for doc in corpus_raw["documents"]:
        for ch in chunk_document(doc, target_tokens=500, overlap_tokens=75, min_tokens=40, max_tokens=650):
            valid_chunks[ch.chunk_id] = (ch.document_id, ch.page_number)

    assert len(valid_chunks) == 16
    assert len(dataset.queries) == 28

    categories = {q.category for q in dataset.queries}
    assert {"factual", "exact_keyword", "technical", "numbers_dates", "identifiers_codes",
            "paraphrased", "conceptual", "multi_chunk", "multi_pdf",
            "filtered_single_pdf", "table", "distractor_terminology", "absent"} <= categories

    for q in dataset.queries:
        for gt in q.relevant_chunks:
            assert gt.chunk_id in valid_chunks, f"{q.query_id}: unknown chunk_id {gt.chunk_id}"
            actual_doc, actual_page = valid_chunks[gt.chunk_id]
            assert gt.document_id == actual_doc, f"{q.query_id}: doc mismatch for {gt.chunk_id}"
            assert gt.page_number == actual_page, f"{q.query_id}: page mismatch for {gt.chunk_id}"
