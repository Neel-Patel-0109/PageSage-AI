"""
Purpose: Real persistent ChromaDB tests for Phase 3 Step 2 (`vector_store.py`).

Uses isolated `tmp_path` directories so real `data/chroma_db/` stays clean.
Includes the MANDATORY 5-step multi-PDF retention, restart persistence,
filtering, individual deletion, and model-version mismatch tests.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from app.schemas import ChunkRecord
from app.services.vector_store import VectorStore, VectorStoreError


def _unit_vec(seed: float, dim: int = 8) -> list[float]:
    """Build a deterministic normalized test vector of length `dim`."""
    raw = [math.sin(seed + i * 0.7) for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


def _make_chunk(
    doc_id: str,
    filename: str,
    index: int,
    page: int,
    text: str,
    *,
    subject: str = "",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{doc_id}_chunk_{index:04d}",
        document_id=doc_id,
        filename=filename,
        chunk_index=index,
        page_number=page,
        page_range=str(page),
        text=text,
        token_count=max(1, len(text.split())),
        section_heading="Section 1",
        content_type="text",
        extraction_method="pymupdf",
        subject=subject,
    )


def _make_store(chroma_dir: Path, **overrides) -> VectorStore:
    defaults = dict(
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=8,
        normalized=True,
    )
    defaults.update(overrides)
    return VectorStore(chroma_dir, **defaults)


def test_mandatory_multi_pdf_retention_restart_and_individual_delete(tmp_path: Path) -> None:
    """
    Mandatory 5-step Phase 3 test:
    1. Store PDF A.
    2. Store PDF B (verify PDF A stays intact!).
    3. Close & reopen store (simulating FastAPI restart) -> both persist.
    4. Delete PDF A -> ONLY PDF A removed; PDF B untouched.
    5. Compare total collection records & document IDs -> zero orphans.
    """
    chroma_dir = tmp_path / "chroma_db"
    store = _make_store(chroma_dir)

    # Step 1: Upload PDF A (2 chunks)
    chunks_a = [
        _make_chunk("doc_001", "Python_Notes.pdf", 1, 1, "Python lists and dictionaries.", subject="Programming"),
        _make_chunk("doc_001", "Python_Notes.pdf", 2, 2, "Python functions and generators.", subject="Programming"),
    ]
    vecs_a = [_unit_vec(1.0), _unit_vec(2.0)]
    assert store.upsert_chunks(chunks_a, vecs_a) == 2
    assert store.count_total() == 2
    assert store.count_by_document("doc_001") == 2

    # Step 2: Upload PDF B (3 chunks) -> PDF A MUST remain!
    chunks_b = [
        _make_chunk("doc_002", "Machine_Learning.pdf", 1, 1, "Introduction to machine learning.", subject="AI"),
        _make_chunk("doc_002", "Machine_Learning.pdf", 2, 2, "Supervised learning classification.", subject="AI"),
        _make_chunk("doc_002", "Machine_Learning.pdf", 3, 4, "Evaluation metrics and F1 score.", subject="AI"),
    ]
    vecs_b = [_unit_vec(3.0), _unit_vec(4.0), _unit_vec(5.0)]
    assert store.upsert_chunks(chunks_b, vecs_b) == 3
    assert store.count_total() == 5
    assert store.count_by_document("doc_001") == 2
    assert store.count_by_document("doc_002") == 3
    assert store.get_document_ids() == ["doc_001", "doc_002"]

    # Step 3: Simulate restart by closing and opening a fresh VectorStore instance
    store.close()
    restarted = _make_store(chroma_dir)
    assert restarted.count_total() == 5
    assert restarted.get_document_ids() == ["doc_001", "doc_002"]

    # Document-scoped filtering check (Phase 4 readiness)
    filtered = restarted.query_by_vector(_unit_vec(3.0), n_results=5, document_ids=["doc_002"])
    returned_docs = {m["document_id"] for m in filtered["metadatas"][0]}
    assert returned_docs == {"doc_002"}

    # Step 4: Delete PDF A ONLY
    deleted_count = restarted.delete_document("doc_001")
    assert deleted_count == 2
    assert restarted.count_by_document("doc_001") == 0
    assert restarted.count_by_document("doc_002") == 3

    # Step 5: Verify total records match surviving metadata (zero orphans)
    stats = restarted.get_stats()
    assert stats["total_embeddings"] == 3
    assert stats["stored_document_ids"] == ["doc_002"]
    doc_b = restarted.get_by_document("doc_002")
    assert len(doc_b["ids"]) == 3
    assert all(m["filename"] == "Machine_Learning.pdf" for m in doc_b["metadatas"])
    assert {m["page_number"] for m in doc_b["metadatas"]} == {1, 2, 4}


def test_duplicate_chunk_ids_and_invalid_vectors_rejected(tmp_path: Path) -> None:
    store = _make_store(tmp_path / "chroma_dup")
    c1 = _make_chunk("doc_a", "a.pdf", 1, 1, "First text.")
    c1_dup = _make_chunk("doc_a", "a.pdf", 1, 1, "Duplicate id text.")

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        store.upsert_chunks([c1, c1_dup], [_unit_vec(1.0), _unit_vec(2.0)])

    with pytest.raises(ValueError, match="dimension mismatch"):
        store.upsert_chunks([c1], [[0.1, 0.2]])

    bad_vec = _unit_vec(1.0)
    bad_vec[0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        store.upsert_chunks([c1], [bad_vec])

    assert store.count_total() == 0


def test_model_version_mismatch_guard_blocks_mixing_vectors(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_guard"
    store_v1 = _make_store(chroma_dir, embedding_version="qwen3-emb-0.6b-v1")
    store_v1.upsert_chunks([_make_chunk("doc_1", "one.pdf", 1, 1, "Hello world.")], [_unit_vec(1.0)])
    store_v1.close()

    store_v2 = _make_store(chroma_dir, embedding_version="qwen3-emb-0.6b-v2")
    with pytest.raises(VectorStoreError, match="Incompatible embedding configuration"):
        store_v2.count_total()


def test_empty_delete_and_metadata_preservation(tmp_path: Path) -> None:
    store = _make_store(tmp_path / "chroma_empty")
    assert store.count_total() == 0
    assert store.delete_document("doc_missing") == 0
    res = store.query_by_vector(_unit_vec(1.0), n_results=3)
    assert res["ids"] == [[]]
