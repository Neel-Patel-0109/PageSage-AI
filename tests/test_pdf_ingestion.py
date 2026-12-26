"""
Purpose: End-to-end tests for the UI testing workflow (Phases 2 + 3):
  Upload PDF -> Validate -> Extract text & tables -> Preview chunks ->
  Embed into persistent ChromaDB -> Preview stored vectors -> Safe delete.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import httpx
import pymupdf
import pytest

from dataclasses import replace

from app.api import documents as documents_api
from app.api import storage as storage_api
from app.config import settings
from app.database import init_db
from app.main import app
from app.services.document_service import DocumentService
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


def _build_sample_pdf_bytes() -> bytes:
    """Create a real 2-page PDF with headings, prose, and a bordered table."""
    doc = pymupdf.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 90), "PageSage AI Test Handbook", fontsize=18)
    p1.insert_text((72, 130), "Employees receive 18 paid annual leaves per calendar year.", fontsize=12)
    p1.insert_text((72, 160), "Reimbursement fee limit is 1,500 INR (18% GST included).", fontsize=12)

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 90), "Department Leave Policy", fontsize=16)
    # Draw a simple 3x3 bordered table so PyMuPDF find_tables detects it cleanly
    x_cols = [72, 220, 350, 500]
    y_rows = [130, 160, 190, 220]
    for y in y_rows:
        p2.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        p2.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    data = [
        ["Department", "Employees", "Annual Leave"],
        ["IT", "25", "18 days"],
        ["HR", "10", "20 days"],
    ]
    for r_idx, row in enumerate(data):
        for c_idx, cell in enumerate(row):
            p2.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), cell, fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_encrypted_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 90), "Secret content")
    pdf_bytes = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner123", user_pw="user123")
    doc.close()
    return pdf_bytes


class _FakeEmbedModel:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def encode(self, texts: list[str], **_kwargs) -> list[list[float]]:
        vecs: list[list[float]] = []
        for idx, text in enumerate(texts):
            raw = [math.sin(len(text) * 0.1 + idx + i * 0.4) for i in range(self.dim)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vecs.append([v / norm for v in raw])
        return vecs


def _isolate_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect app settings and singletons to isolated `tmp_path`."""
    data_dir = tmp_path / "data"
    for sub in ("uploads", "processed", "images", "temp", "chroma_db"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    init_db(data_dir / "pagesage.db")

    patched_settings = replace(settings, data_dir=data_dir, chroma_dir=data_dir / "chroma_db")
    monkeypatch.setattr(documents_api, "settings", patched_settings)
    monkeypatch.setattr(storage_api, "settings", patched_settings)

    store = VectorStore(
        data_dir / "chroma_db",
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=8,
        normalized=True,
    )
    emb = EmbeddingService(expected_dim=8, batch_size=4, normalize=True, model_loader=lambda: _FakeEmbedModel(8))
    doc_svc = DocumentService(db_path=data_dir / "pagesage.db", vector_store=store)
    pipeline = EmbeddingPipeline(db_path=data_dir / "pagesage.db", vector_store=store, embedding_service=emb)

    monkeypatch.setattr(storage_api, "get_vector_store", lambda: store)
    monkeypatch.setattr(storage_api, "get_embedding_service", lambda: emb)
    monkeypatch.setattr(storage_api, "get_document_service", lambda: doc_svc)
    monkeypatch.setattr(storage_api, "get_embedding_pipeline", lambda: pipeline)


def test_ui_testing_flow_upload_inspect_chunks_embed_vectors_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_app(tmp_path, monkeypatch)
    sample_pdf = _build_sample_pdf_bytes()
    encrypted_pdf = _build_encrypted_pdf_bytes()

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as c:
            # 1. Reject fake non-PDF & encrypted PDF
            r_fake = await c.post("/api/upload", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
            r_enc = await c.post("/api/upload", files={"file": ("locked.pdf", encrypted_pdf, "application/pdf")})

            # 2. Upload real 2-page PDF (manual mode so test inspects pre-embedding preview first)
            r_up = await c.post(
                "/api/upload",
                files={"file": ("handbook.pdf", sample_pdf, "application/pdf")},
                data={"auto_index": "false"},
            )
            doc_id = r_up.json()["document_id"]

            # 3. Duplicate upload rejected (409)
            r_dup = await c.post("/api/upload", files={"file": ("copy_name.pdf", sample_pdf, "application/pdf")})

            # 4. List documents & inspect page 2 (table)
            r_list = await c.get("/api/documents")
            r_detail = await c.get(f"/api/documents/{doc_id}")
            r_page2 = await c.get(f"/api/documents/{doc_id}/pages/2")

            # 5. Preview chunks BEFORE embedding
            r_chunks_pre = await c.get(f"/api/documents/{doc_id}/chunks")

            # 6. Generate embeddings & inspect REAL stored vectors in ChromaDB
            r_embed = await c.post(f"/api/documents/{doc_id}/embed")
            r_chunks_post = await c.get(f"/api/documents/{doc_id}/chunks?include_vectors=true&preview_dims=8")

            # 7. Delete cleanly & verify library is empty
            r_del = await c.delete(f"/api/documents/{doc_id}")
            r_after = await c.get("/api/documents")
            return r_fake, r_enc, r_up, r_dup, r_list, r_detail, r_page2, r_chunks_pre, r_embed, r_chunks_post, r_del, r_after

    r_fake, r_enc, r_up, r_dup, r_list, r_detail, r_page2, r_chunks_pre, r_embed, r_chunks_post, r_del, r_after = asyncio.run(_run())

    assert r_fake.status_code == 422
    assert r_enc.status_code == 422
    assert r_up.status_code == 201
    assert r_up.json()["total_pages"] == 2
    assert r_dup.status_code == 409
    assert r_list.json()["total"] == 1
    assert r_detail.status_code == 200
    assert "stored_filename" not in r_detail.json()["document"]

    page2 = r_page2.json()["page"]
    assert "Department Leave Policy" in page2["cleaned_content"]

    pre_data = r_chunks_pre.json()
    assert pre_data["source"] == "preview_not_embedded"
    assert pre_data["stored_in_chroma"] is False
    assert pre_data["total_chunks"] >= 2

    assert r_embed.status_code == 200
    assert r_embed.json()["processing_status"] == "completed"

    post_data = r_chunks_post.json()
    assert post_data["source"] == "chromadb"
    assert post_data["stored_in_chroma"] is True
    assert post_data["chunks"][0]["vector_dim"] == 8
    assert len(post_data["chunks"][0]["vector_preview"]) == 8
    assert abs(post_data["chunks"][0]["vector_norm"] - 1.0) < 0.01

    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"
    assert r_after.json()["total"] == 0
