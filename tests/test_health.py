"""
Purpose: Step 1 verification tests for PageSage AI.

Tests SQLite initialization, interrupted job recovery, `GET /api/health`,
and `GET /` serving without relying on external network services or leaving
test data behind.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from app.config import ensure_directories, settings
from app.database import check_db_health, get_connection, init_db, recover_interrupted_jobs
from app.main import app


def _asgi_get(path: str) -> httpx.Response:
    """Run a GET request directly against the FastAPI ASGI app using httpx."""

    async def _request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            return await client.get(path)

    return asyncio.run(_request())


def test_database_init_and_recovery(tmp_path: Path) -> None:
    """Verify schema creation, health check, and recovery of stuck `processing` rows."""
    db_path = tmp_path / "test_pagesage.db"
    init_db(db_path)

    health = check_db_health(db_path)
    assert health["status"] == "ok"
    assert health["document_count"] == 0

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "doc_test_1",
                "sample.pdf",
                "doc_test_1.pdf",
                "abc123",
                100,
                "processing",
                "2026-12-25T00:00:00+00:00",
                "2026-12-25T00:00:00+00:00",
            ),
        )

    recovered = recover_interrupted_jobs(db_path)
    assert recovered == 1

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT processing_status, error_message FROM documents WHERE document_id = ?",
            ("doc_test_1",),
        ).fetchone()
        assert row is not None
        assert row["processing_status"] == "failed"
        assert row["error_message"] is not None


def test_health_endpoint_returns_real_status() -> None:
    """Verify `GET /api/health` returns valid component states and configured limits."""
    ensure_directories(settings)
    init_db(settings.db_path)

    response = _asgi_get("/api/health")
    assert response.status_code == 200
    data = response.json()

    assert data["app_name"] == settings.app_name
    assert data["database"]["available"] is True
    assert data["pymupdf"]["available"] is True
    assert data["pymupdf4llm"]["available"] is True
    assert data["pillow"]["available"] is True
    assert data["status"] in {"ok", "degraded"}
    assert data["limits"]["max_upload_size_mb"] == settings.max_upload_size_mb
    assert data["limits"]["max_pages"] == settings.max_pages
    assert data["limits"]["processing_concurrency"] == settings.processing_concurrency
    # Ensure internal Windows filesystem paths are never leaked in health output.
    assert "OneDrive" not in response.text
    assert "C:\\" not in response.text


def test_index_page_served() -> None:
    """Verify `GET /` serves the HTML frontend shell."""
    response = _asgi_get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "PageSage AI" in response.text


def test_static_frontend_assets_served() -> None:
    """Verify the built React + Vite frontend bundle in `frontend/dist` serves cleanly."""
    index_resp = _asgi_get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers.get("content-type", "").lower()
    assert 'id="root"' in index_resp.text

    logo_resp = _asgi_get("/logo.svg")
    assert logo_resp.status_code == 200
    assert "image/svg+xml" in logo_resp.headers.get("content-type", "").lower()

    # SPA route fallback serves index.html, while unknown /api/* paths still return 404
    spa_resp = _asgi_get("/chat")
    assert spa_resp.status_code == 200
    assert "text/html" in spa_resp.headers.get("content-type", "").lower()

    api_404 = _asgi_get("/api/does-not-exist")
    assert api_404.status_code == 404
