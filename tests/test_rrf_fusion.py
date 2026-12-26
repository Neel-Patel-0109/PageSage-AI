"""
Purpose: Mathematical unit tests for pure Reciprocal Rank Fusion (`rrf_fusion.py`).

Verifies every formula case using hand-calculated values (zero mocks needed).
"""

from __future__ import annotations

import pytest

from app.services.rrf_fusion import RankedCandidate, fuse_with_rrf


def _cand(cid: str, doc_id: str, filename: str, page: int, score: float, rank: int = 0) -> RankedCandidate:
    return RankedCandidate(
        chunk_id=cid,
        document_id=doc_id,
        filename=filename,
        text=f"Text for {cid}",
        page_number=page,
        page_range=str(page),
        chunk_index=page,
        section_heading="Heading",
        content_type="text",
        extraction_method="pymupdf",
        subject="CS",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        rank=rank,
        raw_score=score,
    )


def test_hand_calculated_rrf_formula_and_ordering() -> None:
    """
    With k=60:
      A: dense=1, bm25=4 -> 1/61 + 1/64 = 0.01639344 + 0.015625   = 0.03201844
      B: dense=2, bm25=2 -> 1/62 + 1/62 = 0.01612903 + 0.01612903 = 0.03225806 (Rank 1!)
      C: dense=3, bm25=1 -> 1/63 + 1/61 = 0.01587302 + 0.01639344 = 0.03226646 (Wait: 1/63 + 1/61 > 2/62!)
      D: dense=4, bm25=None -> 1/64 = 0.015625
      E: dense=None, bm25=3 -> 1/63 = 0.01587302
    Expected exact descending order: C, B, A, E, D!
    """
    dense = [
        _cand("A", "doc_1", "a.pdf", 1, 0.12, 1),
        _cand("B", "doc_1", "a.pdf", 2, 0.18, 2),
        _cand("C", "doc_2", "b.pdf", 3, 0.24, 3),
        _cand("D", "doc_2", "b.pdf", 4, 0.30, 4),
    ]
    bm25 = [
        _cand("C", "doc_2", "b.pdf", 3, 8.2, 1),
        _cand("B", "doc_1", "a.pdf", 2, 6.7, 2),
        _cand("E", "doc_3", "c.pdf", 5, 5.1, 3),
        _cand("A", "doc_1", "a.pdf", 1, 4.3, 4),
    ]

    fused = fuse_with_rrf(dense_results=dense, bm25_results=bm25, top_k=10, rrf_k=60)
    assert [r.chunk_id for r in fused] == ["C", "B", "A", "E", "D"]
    assert [r.final_rank for r in fused] == [1, 2, 3, 4, 5]

    assert fused[0].rrf_score == pytest.approx((1 / 63) + (1 / 61), abs=1e-7)
    assert fused[0].dense_rank == 3 and fused[0].bm25_rank == 1
    assert fused[0].dense_distance == 0.24 and fused[0].bm25_score == 8.2
    assert fused[0].filename == "b.pdf" and fused[0].page_number == 3

    assert fused[1].rrf_score == pytest.approx((1 / 62) + (1 / 62), abs=1e-7)
    assert fused[2].rrf_score == pytest.approx((1 / 61) + (1 / 64), abs=1e-7)
    assert fused[3].dense_rank is None and fused[3].bm25_rank == 3
    assert fused[3].rrf_score == pytest.approx(1 / 63, abs=1e-7)
    assert fused[4].dense_rank == 4 and fused[4].bm25_rank is None
    assert fused[4].rrf_score == pytest.approx(1 / 64, abs=1e-7)


def test_duplicate_chunk_ids_in_same_list_not_double_counted() -> None:
    dense = [
        _cand("X", "doc_1", "x.pdf", 1, 0.1, 1),
        _cand("X", "doc_1", "x.pdf", 1, 0.2, 2),  # duplicate!
        _cand("Y", "doc_1", "x.pdf", 2, 0.3, 3),
    ]
    fused = fuse_with_rrf(dense_results=dense, bm25_results=[], top_k=5, rrf_k=60)
    assert [r.chunk_id for r in fused] == ["X", "Y"]
    # X gets ONLY 1/(60+1), NOT 1/61 + 1/62!
    assert fused[0].rrf_score == pytest.approx(1 / 61, abs=1e-7)
    assert fused[1].dense_rank == 2
    assert fused[1].rrf_score == pytest.approx(1 / 62, abs=1e-7)


def test_single_sided_empty_and_both_empty() -> None:
    dense = [_cand("D1", "doc_1", "a.pdf", 1, 0.15)]
    bm25 = [_cand("B1", "doc_2", "b.pdf", 2, 9.0)]

    assert fuse_with_rrf(dense_results=[], bm25_results=[], top_k=5) == []
    only_d = fuse_with_rrf(dense_results=dense, bm25_results=[], top_k=5)
    assert len(only_d) == 1 and only_d[0].bm25_rank is None
    only_b = fuse_with_rrf(dense_results=[], bm25_results=bm25, top_k=5)
    assert len(only_b) == 1 and only_b[0].dense_rank is None


def test_stable_tie_breaking_custom_k_top_k_and_validation() -> None:
    # Both A (dense=1 only) and B (bm25=1 only) tie at 1/(10+1); chunk_id breaks tie -> A before B
    res = fuse_with_rrf(
        dense_results=[_cand("B", "d", "b.pdf", 1, 0.1)],
        bm25_results=[_cand("A", "d", "a.pdf", 2, 5.0)],
        top_k=2,
        rrf_k=10,
    )
    assert [r.chunk_id for r in res] == ["A", "B"]
    assert res[0].rrf_score == pytest.approx(1 / 11, abs=1e-7)

    # top_k truncation works
    truncated = fuse_with_rrf(
        dense_results=[_cand("A", "d", "a.pdf", 1, 0.1), _cand("B", "d", "a.pdf", 2, 0.2)],
        bm25_results=[],
        top_k=1,
    )
    assert len(truncated) == 1

    with pytest.raises(ValueError, match="top_k"):
        fuse_with_rrf(dense_results=[], bm25_results=[], top_k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        fuse_with_rrf(dense_results=[], bm25_results=[], rrf_k=0)
