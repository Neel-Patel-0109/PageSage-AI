"""
Purpose: Phase 2 FastAPI routes for PDF upload, listing, metadata inspection,
and page-level extraction preview.

Routes keep thin validation/HTTP handling here and delegate PDF validation and
extraction to `file_validator.py` and `ingestion_service.py`.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.api import storage as storage_api
from app.api.storage import get_document_service
from app.config import settings
from app.database import get_connection
from app.services.file_validator import (
    ValidationError,
    stream_to_temp_file,
    validate_pdf_file,
)
from app.services.ingestion_service import ingest_pdf_document
from app.utils.file_utils import generate_document_id, is_within_dir, sanitize_display_filename

logger = logging.getLogger("pagesage.api.documents")

router = APIRouter(prefix="/api", tags=["documents"])

_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")

# Reuses `storage_api.EMBEDDING_JOB_LOCK` so background auto-indexing and manual
# Index button clicks are strictly serialized (one PDF at a time on 16 GB RAM).


def _run_auto_index(document_id: str, json_path: Path) -> None:
    """Background worker that chunks, embeds, and refreshes BM25 one PDF at a time."""
    with storage_api.EMBEDDING_JOB_LOCK:
        if not json_path.is_file():
            logger.warning("Auto-index skipped for '%s': processed JSON missing.", document_id)
            return
        try:
            logger.info("Auto-indexing started for '%s'.", document_id)
            storage_api.get_embedding_pipeline().process_document_from_json(json_path)
            from app.api.retrieval import safe_refresh_bm25

            safe_refresh_bm25()
            logger.info("Auto-indexing completed for '%s'.", document_id)
        except Exception as exc:
            logger.exception("Auto-indexing failed for '%s': %s", document_id, type(exc).__name__)


def _validate_doc_id(document_id: str) -> str:
    clean = (document_id or "").strip()
    if not _SAFE_DOC_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid document_id format.")
    return clean


def _load_processed_json(document_id: str) -> dict[str, Any]:
    json_path = settings.processed_dir / f"{document_id}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Extracted document JSON not found.")
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@router.post("/upload")
def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    auto_index: bool = Form(True),
) -> JSONResponse:
    """
    Upload, validate, deduplicate (SHA-256), extract text/tables/warnings,
    and optionally queue automatic Phase 3 chunking + embedding in the background.
    """
    document_id = generate_document_id()
    display_name = sanitize_display_filename(file.filename)
    temp_path = settings.temp_dir / f"{document_id}.upload.tmp"
    stored_filename = f"{document_id}.pdf"
    final_pdf_path = settings.uploads_dir / stored_filename

    try:
        # 1. Stream upload safely to temp file while enforcing max upload size
        file_size = stream_to_temp_file(
            file.file,
            temp_path,
            max_bytes=settings.max_upload_size_bytes,
        )

        # 2. Validate extension, MIME, %PDF- header, integrity, encryption, pages
        info = validate_pdf_file(
            temp_path,
            original_filename=display_name,
            content_type=file.content_type,
            file_size_bytes=file_size,
            max_pages=settings.max_pages,
        )

        # 3. SHA-256 duplicate content check (avoids duplicate extraction & embeddings)
        existing = get_document_service().find_by_hash(info.file_hash)
        if existing is not None:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "duplicate_document",
                    "detail": (
                        f"Identical PDF content already exists as "
                        f"'{existing['original_filename']}' ({existing['document_id']})."
                    ),
                    "existing_document_id": existing["document_id"],
                },
            )

        # 4. Move validated PDF to safe UUID filename inside data/uploads/
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_path), str(final_pdf_path))

        # 5. Extract pages, tables, warnings & save data/processed/<doc_id>.json
        doc_json = ingest_pdf_document(
            document_id=document_id,
            original_filename=display_name,
            stored_filename=stored_filename,
            file_hash=info.file_hash,
            file_size_bytes=info.file_size_bytes,
            pdf_path=final_pdf_path,
            cfg=settings,
            initial_warnings=list(info.warnings),
        )

        auto_index_queued = False
        if auto_index:
            processed_json = settings.processed_dir / f"{document_id}.json"
            background_tasks.add_task(_run_auto_index, document_id, processed_json)
            auto_index_queued = True

        return JSONResponse(
            status_code=201,
            content={
                "document_id": doc_json["document_id"],
                "original_filename": doc_json["original_filename"],
                "total_pages": doc_json["total_pages"],
                "file_size_bytes": doc_json["file_size_bytes"],
                "processing_status": doc_json["processing_status"],
                "processing_duration_ms": doc_json["processing_duration_ms"],
                "auto_index_queued": auto_index_queued,
                "summary": doc_json["summary"],
                "warnings": doc_json["warnings"],
            },
        )
    except ValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "detail": exc.message},
        )
    except Exception as exc:
        logger.exception("Upload failed for '%s': %s", display_name, type(exc).__name__)
        if final_pdf_path.exists():
            try:
                final_pdf_path.unlink()
            except OSError:
                pass
        return JSONResponse(
            status_code=500,
            content={"error": "upload_failed", "detail": "Failed to process uploaded PDF."},
        )
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        file.file.close()


@router.get("/documents")
def list_documents() -> dict[str, Any]:
    """Return real document summaries stored in SQLite (newest first)."""
    with get_connection(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                document_id, original_filename, file_size_bytes, total_pages,
                processing_status, native_pages, ocr_pages, hybrid_pages,
                table_count, image_count, warning_count,
                chunk_count, stored_embedding_count, embedding_model,
                processing_duration_ms, embedding_duration_ms,
                error_message, created_at, processed_at, updated_at
            FROM documents
            ORDER BY created_at DESC
            """
        ).fetchall()
    documents = [dict(r) for r in rows]
    return {"documents": documents, "total": len(documents)}


@router.get("/documents/{document_id}")
def get_document_detail(document_id: str) -> dict[str, Any]:
    """Return detailed metadata, per-page summaries, and warnings for one PDF."""
    clean_id = _validate_doc_id(document_id)
    with get_connection(settings.db_path) as conn:
        doc_row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (clean_id,),
        ).fetchone()
        if doc_row is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        page_rows = conn.execute(
            "SELECT * FROM pages WHERE document_id = ? ORDER BY page_number ASC",
            (clean_id,),
        ).fetchall()
        warning_rows = conn.execute(
            "SELECT page_number, stage, message, created_at FROM warnings WHERE document_id = ? ORDER BY id ASC",
            (clean_id,),
        ).fetchall()

    doc = dict(doc_row)
    doc.pop("stored_filename", None)  # keep internal storage naming out of detail payload
    if doc.get("metadata_json"):
        try:
            doc["metadata"] = json.loads(doc["metadata_json"])
        except Exception:
            doc["metadata"] = {}
    else:
        doc["metadata"] = {}
    doc.pop("metadata_json", None)

    return {
        "document": doc,
        "pages": [dict(r) for r in page_rows],
        "warnings": [dict(r) for r in warning_rows],
    }


@router.get("/documents/{document_id}/file")
def get_document_pdf_file(document_id: str) -> FileResponse:
    """
    Stream the original validated PDF inline for the Phase 7 PDF viewer.

    Security: validates `document_id` regex, confirms the record exists in SQLite,
    and verifies the resolved path stays strictly inside `settings.uploads_dir`.
    """
    clean_id = _validate_doc_id(document_id)
    with get_connection(settings.db_path) as conn:
        row = conn.execute(
            "SELECT original_filename, stored_filename FROM documents WHERE document_id = ?",
            (clean_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    pdf_path = (settings.uploads_dir / str(row["stored_filename"])).resolve()
    if not is_within_dir(pdf_path, settings.uploads_dir) or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF file is unavailable on disk.")

    safe_name = sanitize_display_filename(str(row["original_filename"]))
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@router.get("/documents/{document_id}/pages/{page_number}")
def get_document_page(document_id: str, page_number: int) -> dict[str, Any]:
    """Return safe page-level extracted text, tables, metrics, and warnings."""
    clean_id = _validate_doc_id(document_id)
    if page_number < 1:
        raise HTTPException(status_code=400, detail="page_number must be >= 1.")

    doc_json = _load_processed_json(clean_id)
    for page in doc_json.get("pages", []):
        if int(page.get("page_number") or 0) == page_number:
            return {
                "document_id": clean_id,
                "filename": doc_json.get("original_filename", ""),
                "total_pages": doc_json.get("total_pages", 0),
                "page": page,
            }
    raise HTTPException(status_code=404, detail=f"Page {page_number} not found.")
