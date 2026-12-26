"""
Purpose: Health check endpoint (`GET /api/health`).

Reports the real runtime status of SQLite, PyMuPDF, PyMuPDF4LLM, Pillow,
Tesseract OCR (including installed language packs), process RAM usage, and
configured Phase 2 limits. Never exposes internal filesystem paths.
"""

from __future__ import annotations

import shutil
from typing import Any

from fastapi import APIRouter

from app.config import resolve_tesseract_cmd, settings
from app.database import check_db_health
from app.schemas import ComponentStatus, HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


def _check_database() -> ComponentStatus:
    """Verify SQLite connectivity and return stored document count."""
    try:
        info = check_db_health(settings.db_path)
        return ComponentStatus(available=True, details=info)
    except Exception as exc:  # pragma: no cover - defensive runtime check
        return ComponentStatus(
            available=False,
            details={"error": type(exc).__name__},
        )


def _check_pymupdf() -> ComponentStatus:
    """Check whether PyMuPDF is installed and report its version."""
    try:
        import pymupdf  # type: ignore

        version = getattr(pymupdf, "VersionBind", None) or getattr(pymupdf, "__version__", None)
        return ComponentStatus(available=True, version=str(version) if version else None)
    except Exception as exc:
        return ComponentStatus(available=False, details={"error": type(exc).__name__})


def _check_pymupdf4llm() -> ComponentStatus:
    """Check whether PyMuPDF4LLM is installed and report its version."""
    try:
        from importlib.metadata import version as pkg_version

        import pymupdf4llm  # type: ignore  # noqa: F401

        version = pkg_version("pymupdf4llm")
        return ComponentStatus(available=True, version=str(version) if version else None)
    except Exception as exc:
        return ComponentStatus(available=False, details={"error": type(exc).__name__})


def _check_pillow() -> ComponentStatus:
    """Check whether Pillow (PIL) is installed and report its version."""
    try:
        import PIL  # type: ignore

        return ComponentStatus(available=True, version=str(PIL.__version__))
    except Exception as exc:
        return ComponentStatus(available=False, details={"error": type(exc).__name__})


def _check_tesseract() -> ComponentStatus:
    """
    Check whether both `pytesseract` and the Tesseract OCR binary exist.

    Important: We never return the full executable path in the API response.
    """
    try:
        import pytesseract  # type: ignore
    except Exception as exc:
        return ComponentStatus(
            available=False,
            details={"reason": f"pytesseract import failed ({type(exc).__name__})"},
        )

    resolved_cmd = resolve_tesseract_cmd(settings.tesseract_cmd)
    if not resolved_cmd:
        return ComponentStatus(
            available=False,
            details={
                "reason": "Tesseract OCR executable not found on PATH, TESSERACT_CMD, or default Windows paths.",
                "requested_languages": settings.ocr_languages,
            },
        )
    pytesseract.pytesseract.tesseract_cmd = resolved_cmd

    try:
        version = str(pytesseract.get_tesseract_version())
        languages = sorted(pytesseract.get_languages(config=""))
        requested = [lang.strip() for lang in settings.ocr_languages.split("+") if lang.strip()]
        missing = [lang for lang in requested if lang not in languages]
        return ComponentStatus(
            available=True,
            version=version,
            details={
                "installed_languages": languages,
                "requested_languages": requested,
                "missing_requested_languages": missing,
            },
        )
    except Exception as exc:
        return ComponentStatus(
            available=False,
            details={"reason": f"Tesseract check failed ({type(exc).__name__})"},
        )


def _get_process_memory_mb() -> float | None:
    """Measure current Python process RAM usage (RSS) in MB via psutil."""
    try:
        import psutil  # type: ignore

        rss_bytes = psutil.Process().memory_info().rss
        return round(rss_bytes / (1024 * 1024), 2)
    except Exception:
        return None


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return real health status for the backend and Phase 2 dependencies."""
    db_status = _check_database()
    pymupdf_status = _check_pymupdf()
    pymupdf4llm_status = _check_pymupdf4llm()
    pillow_status = _check_pillow()
    tesseract_status = _check_tesseract()

    core_ok = db_status.available and pymupdf_status.available and pillow_status.available
    overall = "ok" if (core_ok and tesseract_status.available) else ("degraded" if core_ok else "error")

    limits: dict[str, Any] = {
        "max_upload_size_mb": settings.max_upload_size_mb,
        "max_pages": settings.max_pages,
        "processing_concurrency": settings.processing_concurrency,
        "ocr_dpi": settings.ocr_dpi,
        "ocr_languages": settings.ocr_languages,
        "enable_image_ocr": settings.enable_image_ocr,
        "enable_pymupdf4llm_eval": settings.enable_pymupdf4llm_eval,
    }

    return HealthResponse(
        app_name=settings.app_name,
        status=overall,
        phase="Phase 2 - Step 1 (Bootstrap & Architecture)",
        database=db_status,
        pymupdf=pymupdf_status,
        pymupdf4llm=pymupdf4llm_status,
        pillow=pillow_status,
        tesseract=tesseract_status,
        process_memory_mb=_get_process_memory_mb(),
        limits=limits,
    )
