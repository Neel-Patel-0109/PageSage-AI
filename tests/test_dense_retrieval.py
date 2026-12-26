"""
Purpose: Unit and integration tests for `app/services/dense_retriever.py`.

Covers model reuse, query `prompt_name="query"`, cosine distance, metadata
preservation, single/multi-document & search-all filtering, empty collection,
embedding failure, and ChromaDB failure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.schemas import ChunkRecord
from app.services.dense_retriever import DenseRetriever
from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.vector_store import VectorStore, VectorStoreError


class _FakeQueryModel:
    def __init__(self, vec_map: dict[str, list[float]]) -> None:
        self.vec_map = vec_map
        self.calls: list[dict] = []

    def encode(self, texts: list[str], **kwargs) -> list[list[float]]:
        self.calls.append({"texts": list(texts), "kwargs": dict(kwargs)})
        return [self.vec_map.get(t, [1.0, 0.0, 0.0, 0.0]) for t in texts]


def _seed_store(tmp_path: Path) -> tuple[VectorStore, _FakeQueryModel, DenseRetriever]:
    store = VectorStore(
        tmp_path / "chroma_dense",
        embedding_dim=4,
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        normalized=True,
    )
    chunks = [
        ChunkRecord(
            chunk_id="d1_c1", document_id="doc_1", filename="ml.pdf",
            chunk_index=1, page_number=4, page_range="4",
            section_heading="Supervised Learning", subject="AI",
            text="Supervised learning trains models from labeled examples.", token_count=7,
        ),
        ChunkRecord(
            chunk_id="d2_c1", document_id="doc_2", filename="py.pdf",
            chunk_index=1, page_number=2, page_range="2",
            section_heading="OOP", subject="Programming",
            text="Python supports object-oriented programming.", token_count=5,
        ),
        ChunkRecord(
            chunk_id="d3_c1", document_id="doc_3", filename="sql.pdf",
            chunk_index=1, page_number=7, page_range="7",
            section_heading="Transactions", subject="DB",
            text="ACID guarantees reliable database transactions.", token_count=6,
        ),
    ]
    store.upsert_chunks(
        chunks,
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    )
    fake = _FakeQueryModel(
        {
            "How do models learn from labels?": [0.99, 0.1, 0.0, 0.0],
            "Which language provides OOP?": [0.0, 0.99, 0.05, 0.0],
        }
    )
    emb = EmbeddingService(expected_dim=4, normalize=True, model_loader=lambda: fake)
    return store, fake, DenseRetriever(embedding_service=emb, vector_store=store)


def test_dense_search_all_single_multi_and_subject_filters(tmp_path: Path) -> None:
    _store, fake, dense = _seed_store(tmp_path)

    # Search all PDFs
    res_all = dense.search("How do models learn from labels?", top_k=3)
    assert len(res_all.candidates) == 3
    assert res_all.candidates[0].chunk_id == "d1_c1"
    assert res_all.candidates[0].filename == "ml.pdf"
    assert res_all.candidates[0].page_number == 4
    assert res_all.candidates[0].rank == 1
    assert res_all.candidates[0].raw_score is not None and res_all.candidates[0].raw_score < 0.1
    assert fake.calls[0]["kwargs"]["prompt_name"] == "query"
    assert res_all.query_embedding_ms >= 0.0 and res_all.dense_search_ms >= 0.0

    # Single-document filter
    res_one = dense.search("How do models learn from labels?", top_k=5, document_ids=["doc_2"])
    assert [c.document_id for c in res_one.candidates] == ["doc_2"]

    # Multi-document filter
    res_multi = dense.search("Which language provides OOP?", top_k=5, document_ids=["doc_2", "doc_3"])
    assert {c.document_id for c in res_multi.candidates} == {"doc_2", "doc_3"}
    assert res_multi.candidates[0].chunk_id == "d2_c1"

    # Subject filter
    res_subj = dense.search("How do models learn from labels?", top_k=5, subject="DB")
    assert [c.document_id for c in res_subj.candidates] == ["doc_3"]

    # Model reused across all 4 queries (loaded once)
    assert len(fake.calls) == 4


def test_empty_collection_empty_filter_and_validation(tmp_path: Path) -> None:
    empty_store = VectorStore(tmp_path / "empty_chroma", embedding_dim=4)
    fake = _FakeQueryModel({})
    emb = EmbeddingService(expected_dim=4, model_loader=lambda: fake)
    dense = DenseRetriever(embedding_service=emb, vector_store=empty_store)

    res = dense.search("anything", top_k=3)
    assert res.candidates == []
    assert emb.is_loaded is False  # Empty collection skips loading ~1.2 GB model!

    res_empty_filter = dense.search("anything", document_ids=[])
    assert res_empty_filter.candidates == []

    with pytest.raises(ValueError, match="empty"):
        dense.search("   ")
    with pytest.raises(ValueError, match="top_k"):
        dense.search("hello", top_k=0)


def test_embedding_and_chromadb_failures_surface_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, _fake, dense = _seed_store(tmp_path)

    def fail_embed(_q: str):
        raise EmbeddingError("Model crashed")

    monkeypatch.setattr(dense.embedding_service, "encode_query", fail_embed)
    with pytest.raises(EmbeddingError, match="Model crashed"):
        dense.search("test")

    def fail_query(*_args, **_kwargs):
        raise RuntimeError("Chroma locked")

    monkeypatch.setattr(store, "query_by_vector", fail_query)
    monkeypatch.setattr(dense.embedding_service, "encode_query", lambda _q: [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(VectorStoreError, match="ChromaDB query failed"):
        dense.search("test")
