"""
Purpose: PDF upload validation and security checks (Phase 2).

Validates extension, reported MIME type, `%PDF-` magic header, streaming size
limit (25 MB default), PDF integrity via PyMuPDF, encryption/password state,
page count (1..300 default), and SHA-256 duplicate content detection.

Honest security note: Signature and parser checks verify format validity,
NOT full malware or antivirus scanning. Treat every PDF as untrusted input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.utils.file_utils import compute_sha256


class ValidationError(Exception):
    """Typed validation failure carrying a safe HTTP status code and message."""

    def __init__(self, message: str, *, status_code: int = 400, code: str = "validation_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class ValidatedPdfInfo:
    """Verified facts extracted before full page-by-page ingestion starts."""

    file_hash: str
    file_size_bytes: int
    total_pages: int
    warnings: tuple[str, ...] = ()


def stream_to_temp_file(
    source_stream: BinaryIO,
    temp_path: Path,
    *,
    max_bytes: int,
    read_chunk_bytes: int = 512 * 1024,
) -> int:
    """
    Write an upload stream to `temp_path` while enforcing `max_bytes` immediately.

    Stops reading the moment the limit is exceeded so huge uploads cannot
    exhaust RAM or disk space.
    """
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with temp_path.open("wb") as out:
        while True:
            chunk = source_stream.read(read_chunk_bytes)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise ValidationError(
                    f"File exceeds the maximum upload size of {max_bytes // (1024 * 1024)} MB.",
                    status_code=413,
                    code="file_too_large",
                )
            out.write(chunk)

    if written == 0:
        raise ValidationError("Uploaded file is empty.", status_code=400, code="empty_file")
    return written


def has_pdf_header(file_path: Path) -> bool:
    """Check for the `%PDF-` signature within the first 1024 bytes per PDF spec."""
    with file_path.open("rb") as handle:
        head = handle.read(1024)
    return b"%PDF-" in head


def validate_pdf_file(
    file_path: Path,
    *,
    original_filename: str,
    content_type: str | None,
    file_size_bytes: int,
    max_pages: int,
) -> ValidatedPdfInfo:
    """Run format, signature, integrity, encryption, and page-count checks."""
    warnings: list[str] = []

    if not original_filename.lower().endswith(".pdf"):
        raise ValidationError(
            "Only PDF files (.pdf) are supported.",
            status_code=400,
            code="invalid_extension",
        )

    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if mime and mime not in {"application/pdf", "application/x-pdf", "application/octet-stream"}:
        raise ValidationError(
            f"Unsupported file MIME type: '{mime}'. Expected a PDF document.",
            status_code=400,
            code="invalid_mime_type",
        )
    if mime == "application/octet-stream":
        warnings.append("Browser reported generic MIME type; verified PDF signature directly.")

    if not has_pdf_header(file_path):
        raise ValidationError(
            "This file does not contain a valid PDF header (%PDF-).",
            status_code=422,
            code="invalid_pdf_signature",
        )

    try:
        import pymupdf  # type: ignore

        with pymupdf.open(str(file_path)) as doc:
            if doc.is_encrypted:
                raise ValidationError(
                    "This PDF is password-protected. Please upload an unlocked copy.",
                    status_code=422,
                    code="encrypted_pdf",
                )
            total_pages = int(len(doc))
            if total_pages <= 0:
                raise ValidationError(
                    "This PDF contains zero pages.",
                    status_code=422,
                    code="empty_pdf",
                )
            if total_pages > max_pages:
                raise ValidationError(
                    f"This PDF has {total_pages} pages, exceeding the configured limit of {max_pages}.",
                    status_code=422,
                    code="too_many_pages",
                )
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(
            f"This PDF appears corrupted or unreadable ({type(exc).__name__}).",
            status_code=422,
            code="corrupted_pdf",
        ) from exc

    file_hash = compute_sha256(file_path)
    return ValidatedPdfInfo(
        file_hash=file_hash,
        file_size_bytes=file_size_bytes,
        total_pages=total_pages,
        warnings=tuple(warnings),
    )
