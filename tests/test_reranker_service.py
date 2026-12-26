"""
Purpose: Mocked unit tests for optional `RerankerService` (Phase 6, Step 6.4).

Zero network access and zero real model weights required.
"""

from __future__ import annotations

import time

import pytest

from app.config import load_settings
from app.schemas import RetrievedChunk
from app.services.reranker_service import RerankerError, RerankerService, RerankerTimeoutError


def _chunk(
    chunk_id: str,
    text: str,
    *,
    doc_id: str = "doc_a",
    filename: str = "DocA.pdf",
    page: int = 1,
    rank: int = 1,
    dense_rank: int | None = 1,
    bm25_rank: int | None = 2,
    rrf_score: float = 0.032,
) -> RetrievedChunk:
    return RetrievedChunk(
        final_rank=rank,
        chunk_id=chunk_id,
        document_id=doc_id,
        filename=filename,
        text=text,
        page_number=page,
        page_range=str(page),
        section_heading="Section 1",
        subject="testing",
        dense_rank=dense_rank,
        bm25_rank=bm25_rank,
        dense_distance=0.15,
        bm25_score=4.2,
        rrf_score=rrf_score,
    )


class _FakeCrossEncoder:
    def __init__(self, score_map: dict[str, float] | None = None, delay_s: float = 0.0, raise_exc: Exception | None = None):
        self.score_map = score_map or {}
        self.delay_s = delay_s
        self.raise_exc = raise_exc
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs, batch_size=2, show_progress_bar=False):
        self.calls.append(list(pairs))
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.raise_exc is not None:
            raise self.raise_exc
        return [self.score_map.get(doc, 0.0) for _q, doc in pairs]


def test_rerank_reorders_and_preserves_metadata():
    fake = _FakeCrossEncoder(score_map={"alpha": -3.0, "beta": 8.5, "gamma": 1.2})
    svc = RerankerService(model_loader=lambda: fake, batch_size=2)

    c1 = _chunk("c1", "alpha", doc_id="d1", filename="One.pdf", page=2, rank=1)
    c2 = _chunk("c2", "beta", doc_id="d2", filename="Two.pdf", page=7, rank=2, dense_rank=3, bm25_rank=1)
    c3 = _chunk("c3", "gamma", doc_id="d3", filename="Three.pdf", page=4, rank=3)

    res = svc.rerank("best passage?", [c1, c2, c3], top_k=2)
    assert res.candidates_scored == 3
    assert [c.chunk_id for c in res.chunks] == ["c2", "c3"]
    assert len(fake.calls) == 2  # batch_size=2 -> 2 batches for 3 items

    top = res.chunks[0]
    assert top.final_rank == 1
    assert top.reranker_rank == 1
    assert top.rrf_rank == 2
    assert top.reranker_score == 8.5
    assert top.document_id == "d2"
    assert top.filename == "Two.pdf"
    assert top.page_number == 7
    assert top.dense_rank == 3
    assert top.bm25_rank == 1
    assert top.rrf_score == 0.032
    assert top.text == "beta"


def test_tie_breaking_uses_original_rrf_rank_then_chunk_id():
    fake = _FakeCrossEncoder(score_map={"t1": 2.0, "t2": 2.0, "t3": 2.0})
    svc = RerankerService(model_loader=lambda: fake, batch_size=10)

    chunks = [
        _chunk("c_b", "t1", rank=3),
        _chunk("c_a", "t2", rank=1),
        _chunk("c_c", "t3", rank=1),
    ]
    res = svc.rerank("tie query", chunks)
    # Rank 1 wins over rank 3; between c_a and c_c (both rank 1), chunk_id breaks ties
    assert [c.chunk_id for c in res.chunks] == ["c_a", "c_c", "c_b"]


def test_deduplication_and_empty_short_circuit():
    load_count = 0

    def _loader():
        nonlocal load_count
        load_count += 1
        return _FakeCrossEncoder(score_map={"same": 5.0})

    svc = RerankerService(model_loader=_loader)
    empty_res = svc.rerank("anything", [])
    assert empty_res.chunks == []
    assert empty_res.candidates_scored == 0
    assert load_count == 0  # never loads model for empty set

    dup_res = svc.rerank("q", [_chunk("c1", "same", rank=1), _chunk("c1", "same", rank=2)])
    assert dup_res.candidates_scored == 1
    assert len(dup_res.chunks) == 1
    assert load_count == 1


def test_invalid_scores_rejected():
    svc_nan = RerankerService(model_loader=lambda: _FakeCrossEncoder(score_map={"a": float("nan")}))
    with pytest.raises(RerankerError, match="non-finite"):
        svc_nan.rerank("q", [_chunk("c1", "a")])

    class _ShortEncoder:
        def predict(self, pairs, **_kwargs):
            return []

    svc_short = RerankerService(model_loader=_ShortEncoder)
    with pytest.raises(RerankerError, match="mismatch"):
        svc_short.rerank("q", [_chunk("c1", "a")])


def test_load_failure_inference_failure_and_timeout():
    def _boom():
        raise RuntimeError("missing weights")

    svc_load = RerankerService(model_loader=_boom)
    with pytest.raises(RerankerError, match="Failed to load reranker"):
        svc_load.rerank("q", [_chunk("c1", "a")])

    svc_inf = RerankerService(model_loader=lambda: _FakeCrossEncoder(raise_exc=RuntimeError("boom")))
    with pytest.raises(RerankerError, match="inference failed"):
        svc_inf.rerank("q", [_chunk("c1", "a")])

    svc_slow = RerankerService(
        model_loader=lambda: _FakeCrossEncoder(score_map={"a": 1.0, "b": 2.0}, delay_s=0.6),
        batch_size=1,
        timeout_seconds=1.0,
    )
    with pytest.raises(RerankerTimeoutError, match="timeout"):
        svc_slow.rerank("q", [_chunk("c1", "a"), _chunk("c2", "b")])


def test_lazy_load_once_unload_and_config_defaults():
    loads = 0

    def _loader():
        nonlocal loads
        loads += 1
        return _FakeCrossEncoder(score_map={"x": 1.0})

    svc = RerankerService(model_loader=_loader)
    assert svc.is_loaded is False
    svc.rerank("q", [_chunk("c1", "x")])
    svc.rerank("q", [_chunk("c1", "x")])
    assert loads == 1
    assert svc.is_loaded is True
    svc.unload()
    assert svc.is_loaded is False

    cfg = load_settings()
    assert cfg.reranker_enabled is False
    assert cfg.reranker_candidate_k == 10
    assert cfg.reranker_model == "Qwen/Qwen3-Reranker-0.6B"
