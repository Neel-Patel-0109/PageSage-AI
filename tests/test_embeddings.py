"""
Purpose: Deterministic unit tests for `app/services/embedding_service.py`.

Tests lazy loading, batch processing, empty-input rejection, dimension checks,
non-finite (NaN/Inf) rejection, model-load error handling, unload(), tokenizer
fallback, and document vs. query `prompt_name` consistency — all WITHOUT
downloading the ~1.2 GB `Qwen/Qwen3-Embedding-0.6B` weights.
"""

from __future__ import annotations

import math

import pytest

from app.services.embedding_service import EmbeddingError, EmbeddingService


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class _FakeSentenceModel:
    """Minimal fake mimicking SentenceTransformer.encode()."""

    def __init__(self, dim: int = 8, *, bad_value: float | None = None, fail_on_call: int | None = None) -> None:
        self.dim = dim
        self.bad_value = bad_value
        self.fail_on_call = fail_on_call
        self.calls: list[dict] = []
        self.tokenizer = _FakeTokenizer()

    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        self.calls.append({"texts": list(texts), "kwargs": dict(kwargs)})
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("Simulated CPU OOM during batch")

        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            raw = [math.sin(len(text) + idx + i * 0.3) for i in range(self.dim)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vec = [v / norm for v in raw]
            if self.bad_value is not None:
                vec[0] = self.bad_value
            vectors.append(vec)
        return vectors


def test_lazy_load_once_batching_and_progress() -> None:
    load_count = 0
    fake_model = _FakeSentenceModel(dim=8)

    def loader():
        nonlocal load_count
        load_count += 1
        return fake_model

    svc = EmbeddingService(expected_dim=8, batch_size=2, normalize=True, model_loader=loader)
    assert svc.is_loaded is False

    progress_events: list[tuple[int, int]] = []
    texts = ["Chunk one", "Chunk two", "Chunk three", "Chunk four", "Chunk five"]
    vectors = svc.encode_documents(texts, on_batch_done=lambda done, total: progress_events.append((done, total)))

    assert load_count == 1  # Loaded only ONCE across all 3 batches
    assert svc.is_loaded is True
    assert len(vectors) == 5
    assert all(len(v) == 8 for v in vectors)
    assert len(fake_model.calls) == 3  # batch sizes: 2, 2, 1
    assert progress_events == [(2, 5), (4, 5), (5, 5)]
    # Document chunks MUST NOT use `prompt_name`
    assert all("prompt_name" not in call["kwargs"] for call in fake_model.calls)
    assert all(call["kwargs"]["normalize_embeddings"] is True for call in fake_model.calls)

    # Query MUST use `prompt_name="query"` with the exact same model/dim/normalization
    query_vec = svc.encode_query("What is RAG?")
    assert len(query_vec) == 8
    assert load_count == 1  # Reused loaded model!
    assert fake_model.calls[-1]["kwargs"]["prompt_name"] == "query"
    assert fake_model.calls[-1]["kwargs"]["normalize_embeddings"] is True

    # Real tokenizer used when model is loaded
    assert svc.count_tokens("hello world test") == 3

    # Unload releases model reference cleanly
    svc.unload()
    assert svc.is_loaded is False


def test_empty_inputs_and_fallback_tokenizer() -> None:
    svc = EmbeddingService(expected_dim=8, model_loader=lambda: _FakeSentenceModel(dim=8))
    assert svc.encode_documents([]) == []
    assert svc.is_loaded is False  # Empty list must NOT trigger model load

    # Before loading, count_tokens falls back to estimate_tokens without loading model
    assert svc.count_tokens("one two three four") >= 4
    assert svc.is_loaded is False

    with pytest.raises(ValueError, match="empty text"):
        svc.encode_documents(["valid chunk", "   "])

    with pytest.raises(ValueError, match="empty"):
        svc.encode_query("   ")


def test_dimension_mismatch_and_non_finite_vectors_rejected() -> None:
    svc_dim = EmbeddingService(expected_dim=8, model_loader=lambda: _FakeSentenceModel(dim=4))
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        svc_dim.encode_documents(["Hello"])

    svc_nan = EmbeddingService(expected_dim=8, model_loader=lambda: _FakeSentenceModel(dim=8, bad_value=float("nan")))
    with pytest.raises(EmbeddingError, match="Non-finite"):
        svc_nan.encode_documents(["Hello"])

    svc_inf = EmbeddingService(expected_dim=8, model_loader=lambda: _FakeSentenceModel(dim=8, bad_value=float("inf")))
    with pytest.raises(EmbeddingError, match="Non-finite"):
        svc_inf.encode_documents(["Hello"])


def test_model_load_failure_and_partial_batch_failure_raise_clear_errors() -> None:
    def broken_loader():
        raise ConnectionError("Hugging Face unreachable")

    svc_broken = EmbeddingService(expected_dim=8, model_loader=broken_loader)
    with pytest.raises(EmbeddingError, match="Failed to load embedding model"):
        svc_broken.encode_documents(["Hello"])

    fake_fail = _FakeSentenceModel(dim=8, fail_on_call=2)
    svc_fail = EmbeddingService(expected_dim=8, batch_size=2, model_loader=lambda: fake_fail)
    with pytest.raises(EmbeddingError, match="Embedding generation failed"):
        svc_fail.encode_documents(["one", "two", "three", "four"])
