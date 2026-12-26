"""
Purpose: Tests for Phase 7 additive backend APIs (persistent conversations,
messages isolation, validated mutable settings, real monitoring summary, and
safe inline PDF file streaming).

All tests isolate SQLite & uploaded PDFs inside `tmp_path` — real `data/` untouched.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import httpx

from app.api import chat as chat_api
from app.api import conversations as conv_api
from app.api import documents as docs_api
from app.config import settings
from app.database import get_connection, init_db, utc_now_iso
from app.main import app


def _make_client():
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000")


def test_conversations_crud_and_isolation(tmp_path: Path, monkeypatch):
    cfg = dataclasses.replace(settings, data_dir=tmp_path)
    init_db(cfg.db_path)
    monkeypatch.setattr(conv_api, "settings", cfg)
    monkeypatch.setattr(chat_api, "settings", cfg)

    async def _run():
        async with _make_client() as client:
            r1 = await client.post("/api/conversations", json={"title": "Python Chat", "document_ids": ["doc_1"]})
            assert r1.status_code == 201
            c1 = r1.json()["conversation_id"]

            r2 = await client.post("/api/conversations", json={"title": "SQL Chat"})
            assert r2.status_code == 201
            c2 = r2.json()["conversation_id"]
            assert c1 != c2

            lst = await client.get("/api/conversations")
            assert lst.status_code == 200
            assert lst.json()["total"] == 2

            # Invalid ID -> 400; missing ID -> 404
            assert (await client.get("/api/conversations/bad$id")).status_code == 400
            assert (await client.get("/api/conversations/conv_missing123")).status_code == 404

            # Delete c1 leaves c2 completely intact
            del_r = await client.delete(f"/api/conversations/{c1}")
            assert del_r.status_code == 200
            assert (await client.get(f"/api/conversations/{c1}")).status_code == 404
            assert (await client.get(f"/api/conversations/{c2}")).status_code == 200

    asyncio.run(_run())


def test_settings_validation_persistence_and_monitoring(tmp_path: Path, monkeypatch):
    cfg = dataclasses.replace(settings, data_dir=tmp_path)
    init_db(cfg.db_path)
    monkeypatch.setattr(conv_api, "settings", cfg)

    async def _run():
        async with _make_client() as client:
            initial = await client.get("/api/settings")
            assert initial.status_code == 200
            data = initial.json()
            assert data["settings"]["reranker_enabled"] is False
            # No secrets or Windows filesystem paths exposed
            assert "C:\\" not in initial.text
            assert "OneDrive" not in initial.text

            # Reject out-of-bounds value
            bad = await client.put("/api/settings", json={"retrieval_top_k": 999})
            assert bad.status_code == 422

            # Persist valid update
            upd = await client.put("/api/settings", json={"retrieval_top_k": 6, "rrf_k": 45, "generation_temperature": 0.3})
            assert upd.status_code == 200
            assert upd.json()["settings"]["retrieval_top_k"] == 6
            assert upd.json()["settings"]["rrf_k"] == 45

            after = await client.get("/api/settings")
            assert after.json()["settings"]["retrieval_top_k"] == 6

            mon = await client.get("/api/monitoring")
            assert mon.status_code == 200
            m = mon.json()
            assert m["documents"]["total"] == 0
            assert m["chat_latency"]["measured_requests"] == 0

    asyncio.run(_run())


def test_pdf_file_endpoint_streams_safely(tmp_path: Path, monkeypatch):
    cfg = dataclasses.replace(settings, data_dir=tmp_path)
    cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
    init_db(cfg.db_path)
    monkeypatch.setattr(docs_api, "settings", cfg)

    pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
    (cfg.uploads_dir / "doc_view1.pdf").write_bytes(pdf_bytes)
    now = utc_now_iso()
    with get_connection(cfg.db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, total_pages, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, 'completed', ?, ?)
            """,
            ("doc_view1", "Guide.pdf", "doc_view1.pdf", "hash_view1", len(pdf_bytes), now, now),
        )

    async def _run():
        async with _make_client() as client:
            ok = await client.get("/api/documents/doc_view1/file")
            assert ok.status_code == 200
            assert "application/pdf" in ok.headers.get("content-type", "")
            assert ok.content == pdf_bytes
            assert "inline" in ok.headers.get("content-disposition", "")

            assert (await client.get("/api/documents/..%2Fsecret/file")).status_code in {400, 404}
            assert (await client.get("/api/documents/doc_missing/file")).status_code == 404

    asyncio.run(_run())
