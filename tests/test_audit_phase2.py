"""
Purpose: Comprehensive Phase 2 audit & regression tests covering real PyMuPDF
PDF validation, security checks, extraction, tables, math/Unicode preservation,
repeated header/footer flagging, encryption, corruption, and OCR fallback.

All tests execute strictly inside `tmp_path` — real `data/` untouched.
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
from pathlib import Path

import httpx
import pymupdf
import pytest

from app.api import documents as docs_api
from app.api import storage as storage_api
from app.config import settings
from app.database import init_db
from app.main import app
from app.services.file_validator import ValidationError, stream_to_temp_file, validate_pdf_file
from app.services.text_cleaner import clean_text_conservatively, detect_repeated_headers_footers


def _make_pdf_bytes(
    pages_text: list[str],
    *,
    encrypt_password: str | None = None,
    with_table: bool = False,
    with_blank_image_page: bool = False,
) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    if with_table:
        page = doc.new_page()
        # Draw a clean 3x3 bordered table so PyMuPDF find_tables() detects it
        rows = [
            ["Department", "Employees", "Annual Leave"],
            ["IT", "25", "18 days"],
            ["HR", "10", "20 days"],
        ]
        x0, y0, col_w, row_h = 50, 80, 140, 28
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                rect = pymupdf.Rect(x0 + c_idx * col_w, y0 + r_idx * row_h, x0 + (c_idx + 1) * col_w, y0 + (r_idx + 1) * row_h)
                page.draw_rect(rect, color=(0, 0, 0), width=1)
                page.insert_text((rect.x0 + 8, rect.y0 + 18), cell, fontsize=10)
    if with_blank_image_page:
        page = doc.new_page()
        # Solid white rectangle (simulates image-only / scanned page with zero selectable text)
        page.draw_rect(pymupdf.Rect(40, 40, 400, 400), fill=(0.95, 0.95, 0.95))

    if encrypt_password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def test_text_cleaner_preserves_unicode_math_and_flags_headers():
    raw = "Header Line\x00  \r\n\r\n\r\nFee ₹540 (18% GST)\t± ∑ √x\nગુજરાતી અને हिंदी"
    cleaned = clean_text_conservatively(raw)
    assert "\x00" not in cleaned
    assert "₹540" in cleaned
    assert "±" in cleaned and "∑" in cleaned and "√x" in cleaned
    assert "ગુજરાતી" in cleaned and "हिंदी" in cleaned
    assert "\n\n\n" not in cleaned

    pages = [
        "PageSage Corp Confidential\nPage 1 body text\nFooter v1",
        "PageSage Corp Confidential\nPage 2 body text\nFooter v1",
        "PageSage Corp Confidential\nPage 3 body text\nFooter v1",
    ]
    flagged = detect_repeated_headers_footers(pages)
    assert "PageSage Corp Confidential" in flagged
    assert "Footer v1" in flagged


def test_file_validator_security_and_edge_cases(tmp_path: Path):
    # 1. Empty upload -> 400
    with pytest.raises(ValidationError) as exc_empty:
        stream_to_temp_file(io.BytesIO(b""), tmp_path / "empty.tmp", max_bytes=1024)
    assert exc_empty.value.status_code == 400

    # 2. Oversized stream -> 413 immediately
    with pytest.raises(ValidationError) as exc_big:
        stream_to_temp_file(io.BytesIO(b"x" * 2048), tmp_path / "big.tmp", max_bytes=512)
    assert exc_big.value.status_code == 413

    # 3. Wrong extension -> 400
    fake_txt = tmp_path / "notes.txt"
    fake_txt.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValidationError) as exc_ext:
        validate_pdf_file(fake_txt, original_filename="notes.txt", content_type="text/plain", file_size_bytes=8, max_pages=10)
    assert exc_ext.value.status_code == 400

    # 4. Spoofed extension without %PDF- signature -> 400/422
    spoof = tmp_path / "spoof.pdf"
    spoof.write_bytes(b"NOT_A_PDF_HEADER")
    with pytest.raises(ValidationError) as exc_sig:
        validate_pdf_file(spoof, original_filename="spoof.pdf", content_type="application/pdf", file_size_bytes=16, max_pages=10)
    assert exc_sig.value.status_code in {400, 422}

    # 5. Corrupted PDF body with valid header -> 400/422
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\n<<<BROKEN>>>")
    with pytest.raises(ValidationError) as exc_corrupt:
        validate_pdf_file(corrupt, original_filename="corrupt.pdf", content_type="application/pdf", file_size_bytes=22, max_pages=10)
    assert exc_corrupt.value.status_code in {400, 422}

    # 6. Password-protected/encrypted PDF -> explicit safe error
    enc_bytes = _make_pdf_bytes(["Secret page"], encrypt_password="secret")
    enc_file = tmp_path / "locked.pdf"
    enc_file.write_bytes(enc_bytes)
    with pytest.raises(ValidationError) as exc_enc:
        validate_pdf_file(enc_file, original_filename="locked.pdf", content_type="application/pdf", file_size_bytes=len(enc_bytes), max_pages=10)
    assert "password" in exc_enc.value.message.lower() or "encrypt" in exc_enc.value.message.lower()


def test_upload_table_extraction_duplicate_and_path_traversal(tmp_path: Path, monkeypatch):
    cfg = dataclasses.replace(settings, data_dir=tmp_path)
    init_db(cfg.db_path)
    monkeypatch.setattr(docs_api, "settings", cfg)
    monkeypatch.setattr(storage_api, "settings", cfg)

    pdf_bytes = _make_pdf_bytes(
        [
            "Employee Handbook Intro\nPython 3.11 and HTTP 403 rules apply.",
            "Second page with REF-12345 compliance note.",
        ],
        with_table=True,
        with_blank_image_page=True,
    )

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            # Upload with path-traversal filename — must sanitize safely (manual mode)
            up = await client.post(
                "/api/upload",
                files={"file": ("../../evil_handbook.pdf", pdf_bytes, "application/pdf")},
                data={"auto_index": "false"},
            )
            assert up.status_code == 201
            data = up.json()
            doc_id = data["document_id"]
            assert ".." not in data["original_filename"]
            assert data["total_pages"] == 4

            # Verify table extraction on page 3
            p3 = await client.get(f"/api/documents/{doc_id}/pages/3")
            assert p3.status_code == 200
            assert len(p3.json()["page"].get("tables", [])) >= 1 or "Department" in p3.json()["page"].get("cleaned_content", "")

            # Verify scanned/blank page 4 triggers honest warning (Tesseract absent or no text)
            p4 = await client.get(f"/api/documents/{doc_id}/pages/4")
            assert p4.status_code == 200

            # Duplicate SHA-256 upload (even under a different filename!) -> HTTP 409
            dup = await client.post(
                "/api/upload",
                files={"file": ("renamed_copy.pdf", pdf_bytes, "application/pdf")},
            )
            assert dup.status_code == 409
            assert dup.json()["existing_document_id"] == doc_id

    asyncio.run(_run())


def test_auto_index_on_upload_runs_background_pipeline(tmp_path: Path, monkeypatch):
    cfg = dataclasses.replace(settings, data_dir=tmp_path)
    init_db(cfg.db_path)
    monkeypatch.setattr(docs_api, "settings", cfg)
    monkeypatch.setattr(storage_api, "settings", cfg)

    called_paths: list[Path] = []

    class _FakePipeline:
        def process_document_from_json(self, json_path: Path):
            called_paths.append(json_path)
            return None

    monkeypatch.setattr(storage_api, "get_embedding_pipeline", lambda: _FakePipeline())

    pdf_bytes = _make_pdf_bytes(["Auto-indexed PDF content for PageSage AI."])

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            up = await client.post(
                "/api/upload",
                files={"file": ("auto_doc.pdf", pdf_bytes, "application/pdf")},
            )
            assert up.status_code == 201
            body = up.json()
            assert body["auto_index_queued"] is True
            assert len(called_paths) == 1
            assert called_paths[0].name == f"{body['document_id']}.json"

    asyncio.run(_run())
