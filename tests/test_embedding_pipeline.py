"""
Purpose: End-to-end tests covering `EmbeddingPipeline`, `DocumentService`,
SHA-256 duplicate lookup, safe multi-store deletion, partial failures
(`failed` / `cleanup_failed`), and `app/api/storage.py`.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import httpx
import pytest

from app.api import storage as storage_api
from app.database import get_connection, init_db, utc_now_iso
from app.main import app
from app.services.document_service import DocumentService
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.vector_store import VectorStore


class _DeterministicModel:
    """Fast fake embedding model producing deterministic unit vectors."""

    def __init__(self, dim: int = 8, *, fail_after_calls: int | None = None) -> None:
        self.dim = dim
        self.fail_after_calls = fail_after_calls
        self.calls = 0

    def encode(self, texts: list[str], **_kwargs) -> list[list[float]]:
        self.calls += 1
        if self.fail_after_calls is not None and self.calls > self.fail_after_calls:
            raise RuntimeError("Simulated embedding crash")
        out: list[list[float]] = []
        for idx, text in enumerate(texts):
            raw = [math.sin(len(text) * 0.1 + idx + i * 0.5) for i in range(self.dim)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            out.append([v / norm for v in raw])
        return out


def _seed_doc_row(db_path: Path, doc_id: str, filename: str, file_hash: str) -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, total_pages, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, filename, f"{doc_id}.pdf", file_hash, 1024, 2, "extracted", now, now),
        )


def _setup_env(tmp_path: Path, *, model: _DeterministicModel | None = None):
    db_path = tmp_path / "pagesage.db"
    chroma_dir = tmp_path / "chroma_db"
    uploads_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    images_dir = tmp_path / "images"
    for d in (uploads_dir, processed_dir, images_dir):
        d.mkdir(parents=True, exist_ok=True)

    init_db(db_path)
    store = VectorStore(
        chroma_dir,
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=8,
        normalized=True,
    )
    fake_model = model or _DeterministicModel(dim=8)
    emb_svc = EmbeddingService(
        expected_dim=8,
        batch_size=2,
        normalize=True,
        model_loader=lambda: fake_model,
    )
    pipeline = EmbeddingPipeline(
        db_path=db_path,
        vector_store=store,
        embedding_service=emb_svc,
        target_tokens=80,
        overlap_tokens=15,
        min_tokens=10,
        max_tokens=120,
    )
    doc_service = DocumentService(db_path=db_path, vector_store=store)
    return db_path, chroma_dir, uploads_dir, processed_dir, images_dir, store, pipeline, doc_service


def test_full_multi_pdf_pipeline_persistence_and_safe_deletion(tmp_path: Path) -> None:
    db_path, chroma_dir, uploads_dir, processed_dir, images_dir, store, pipeline, doc_service = _setup_env(tmp_path)

    # Seed PDF A & PDF B metadata + files
    _seed_doc_row(db_path, "doc_a", "Python_Notes.pdf", "hash_aaa")
    _seed_doc_row(db_path, "doc_b", "ML_Notes.pdf", "hash_bbb")

    for doc_id in ("doc_a", "doc_b"):
        (uploads_dir / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
        img_dir = images_dir / doc_id
        img_dir.mkdir(exist_ok=True)
        (img_dir / "page_1_img_1.png").write_bytes(b"png")

    doc_a_json = {
        "document_id": "doc_a",
        "original_filename": "Python_Notes.pdf",
        "total_pages": 2,
        "metadata": {"subject": "Programming"},
        "pages": [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Python lists and tuples."},
            {"page_number": 2, "extraction_method": "pymupdf", "cleaned_content": "Dictionaries map keys to values."},
        ],
    }
    doc_b_json = {
        "document_id": "doc_b",
        "original_filename": "ML_Notes.pdf",
        "total_pages": 2,
        "metadata": {"subject": "AI"},
        "pages": [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Supervised learning uses labels."},
            {"page_number": 2, "extraction_method": "tesseract", "cleaned_content": "F1 score balances precision and recall."},
        ],
    }
    (processed_dir / "doc_a.json").write_text(json.dumps(doc_a_json), encoding="utf-8")
    (processed_dir / "doc_b.json").write_text(json.dumps(doc_b_json), encoding="utf-8")

    # Index PDF A and PDF B sequentially
    res_a = pipeline.process_document_from_json(processed_dir / "doc_a.json")
    res_b = pipeline.process_document_from_json(processed_dir / "doc_b.json")
    assert res_a.processing_status == "completed"
    assert res_b.processing_status == "completed"
    assert res_a.stored_embedding_count == 2
    assert res_b.stored_embedding_count == 2

    # SHA-256 duplicate lookup ignores filename differences
    dup = doc_service.find_by_hash("HASH_AAA")
    assert dup is not None and dup["document_id"] == "doc_a"

    # Real stats match across SQLite and ChromaDB
    stats = doc_service.get_storage_stats()
    assert stats.total_documents == 2
    assert stats.completed_documents == 2
    assert stats.total_sql_chunks == 4
    assert stats.total_chroma_embeddings == 4
    assert stats.is_consistent is True

    # Simulate restart by reopening VectorStore + DocumentService
    store.close()
    restarted_store = VectorStore(
        chroma_dir,
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=8,
        normalized=True,
    )
    restarted_doc_service = DocumentService(db_path=db_path, vector_store=restarted_store)
    assert restarted_doc_service.get_storage_stats().total_chroma_embeddings == 4

    # Delete PDF A safely -> ONLY PDF A removed across ALL stores
    delete_res = restarted_doc_service.delete_document_safely(
        "doc_a",
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
        images_dir=images_dir,
    )
    assert delete_res.status == "deleted"
    assert delete_res.chroma_deleted_count == 2
    assert set(delete_res.files_deleted) == {"original_pdf", "processed_json", "extracted_images"}
    assert not (uploads_dir / "doc_a.pdf").exists()
    assert not (processed_dir / "doc_a.json").exists()
    assert not (images_dir / "doc_a").exists()

    # Verify PDF B is 100% untouched everywhere
    assert (uploads_dir / "doc_b.pdf").exists()
    assert (processed_dir / "doc_b.json").exists()
    assert (images_dir / "doc_b" / "page_1_img_1.png").exists()
    after = restarted_doc_service.get_storage_stats()
    assert after.total_documents == 1
    assert after.total_sql_chunks == 2
    assert after.total_chroma_embeddings == 2
    assert after.is_consistent is True


def test_empty_doc_and_embedding_failure_mark_failed(tmp_path: Path) -> None:
    db_path, _, _, _, _, store, pipeline, doc_service = _setup_env(tmp_path)

    _seed_doc_row(db_path, "doc_empty", "empty.pdf", "hash_empty")
    with pytest.raises(ValueError, match="No readable"):
        pipeline.process_document({"document_id": "doc_empty", "total_pages": 1, "pages": []})
    st_empty = doc_service.get_embedding_status("doc_empty")
    assert st_empty is not None and st_empty.processing_status == "failed"
    assert store.count_total() == 0

    # Simulate embedding crash mid-pipeline
    db2, _, _, _, _, store2, pipe2, doc_svc2 = _setup_env(
        tmp_path / "fail_case",
        model=_DeterministicModel(dim=8, fail_after_calls=0),
    )
    _seed_doc_row(db2, "doc_fail", "fail.pdf", "hash_fail")
    with pytest.raises(EmbeddingError):
        pipe2.process_document(
            {
                "document_id": "doc_fail",
                "total_pages": 1,
                "pages": [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Some valid text."}],
            }
        )
    st_fail = doc_svc2.get_embedding_status("doc_fail")
    assert st_fail is not None and st_fail.processing_status == "failed"
    assert st_fail.stored_embedding_count == 0
    with get_connection(db2) as conn:
        statuses = [r["embedding_status"] for r in conn.execute("SELECT embedding_status FROM chunks WHERE document_id='doc_fail'").fetchall()]
        assert statuses == ["failed"]
    assert store2.count_total() == 0


def test_safe_replacement_removes_only_stale_chunks_after_upsert(tmp_path: Path) -> None:
    db_path, _, _, _, _, store, pipeline, doc_service = _setup_env(tmp_path)
    _seed_doc_row(db_path, "doc_rep", "rep.pdf", "hash_rep")

    # Initial version: 3 pages -> 3 chunks
    pipeline.process_document(
        {
            "document_id": "doc_rep",
            "total_pages": 3,
            "pages": [
                {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Page one content."},
                {"page_number": 2, "extraction_method": "pymupdf", "cleaned_content": "Page two content."},
                {"page_number": 3, "extraction_method": "pymupdf", "cleaned_content": "Page three content."},
            ],
        }
    )
    assert store.count_by_document("doc_rep") == 3

    # Shorter updated version: 1 page -> 1 chunk (stale chunks 2 & 3 cleaned AFTER upsert)
    res = pipeline.process_document(
        {
            "document_id": "doc_rep",
            "total_pages": 1,
            "pages": [
                {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Updated single page."},
            ],
        }
    )
    assert res.stored_embedding_count == 1
    assert store.count_by_document("doc_rep") == 1
    assert doc_service.get_storage_stats().is_consistent is True


def test_partial_deletion_marks_cleanup_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, _, uploads_dir, processed_dir, images_dir, store, pipeline, doc_service = _setup_env(tmp_path)
    _seed_doc_row(db_path, "doc_stuck", "stuck.pdf", "hash_stuck")
    pipeline.process_document(
        {
            "document_id": "doc_stuck",
            "total_pages": 1,
            "pages": [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Keep me if delete fails."}],
        }
    )

    def broken_delete(_doc_id: str) -> int:
        raise RuntimeError("Disk locked")

    monkeypatch.setattr(store, "delete_document", broken_delete)

    res = doc_service.delete_document_safely(
        "doc_stuck",
        uploads_dir=uploads_dir,
        processed_dir=processed_dir,
        images_dir=images_dir,
    )
    assert res.status == "cleanup_failed"
    assert len(res.errors) == 1
    row = doc_service.get_document_row("doc_stuck")
    assert row is not None
    assert row["processing_status"] == "cleanup_failed"
    assert row["deletion_status"] == "cleanup_failed"


def test_storage_api_routes_real_stats_and_error_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, _, _, _, _, store, _, doc_service = _setup_env(tmp_path)
    monkeypatch.setattr(storage_api, "get_document_service", lambda: doc_service)
    monkeypatch.setattr(storage_api, "get_vector_store", lambda: store)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            r_stats = await client.get("/api/storage/stats")
            r_bad = await client.get("/api/documents/../evil/embedding-status")
            r_bad2 = await client.get("/api/documents/bad!id/embedding-status")
            r_404 = await client.get("/api/documents/doc_missing/embedding-status")
            r_del_404 = await client.delete("/api/documents/doc_missing")
            return r_stats, r_bad, r_bad2, r_404, r_del_404

    r_stats, r_bad, r_bad2, r_404, r_del_404 = asyncio.run(_run())
    assert r_stats.status_code == 200
    data = r_stats.json()
    assert data["collection_name"] == "pagesage_documents"
    assert data["total_documents"] == 0
    assert data["total_chroma_embeddings"] == 0
    assert data["is_consistent"] is True
    assert r_bad.status_code in {400, 404}
    assert r_bad2.status_code == 400
    assert r_404.status_code == 404
    assert r_del_404.status_code == 404
