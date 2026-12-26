"""
Purpose: Safe filename generation, streaming SHA-256 hashing, and
path-traversal guards for PDF uploads and storage cleanup.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def generate_document_id() -> str:
    """Create a collision-resistant safe internal document identifier."""
    return f"doc_{uuid.uuid4().hex[:12]}"


def sanitize_display_filename(raw_filename: str | None) -> str:
    """
    Sanitize an uploaded filename for safe display metadata ONLY.

    Note: The file saved on disk ALWAYS uses `doc_<id>.pdf`, never user input.
    """
    base = Path((raw_filename or "document.pdf").replace("\\", "/")).name.strip()
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        return "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:160]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest in streaming chunks (low RAM on large PDFs)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().lower()


def is_within_dir(candidate: Path, base_dir: Path) -> bool:
    """Ensure `candidate` resolves strictly inside `base_dir` (blocks `../`)."""
    try:
        candidate.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False
