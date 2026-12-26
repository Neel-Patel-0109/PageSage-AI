"""
Purpose: Page-by-page PDF ingestion & structured extraction service (Phase 2).

Coordinates:
1. Opens validated PDF with PyMuPDF (`pymupdf.open`) one page at a time.
2. Extracts raw page text, rotation metadata, and evaluates text quality.
3. Extracts structured tables via PyMuPDF `find_tables()` -> rows/headers +
   Markdown (preserves row/column alignment and flags uneven/uncertain tables).
4. Optionally builds structured Markdown (`structured_content`) via PyMuPDF4LLM.
5. Detects likely scanned/garbled pages and runs Tesseract OCR fallback when
   Tesseract is installed — or records an honest warning if OCR is unavailable.
6. Applies conservative text cleaning keeping raw/cleaned/structured separate.
7. Writes `data/processed/<doc_id>.json` atomically and syncs SQLite metadata
   (`documents`, `pages`, `warnings`) so Phase 3 chunking/embedding can run next.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from app.config import Settings, resolve_tesseract_cmd
from app.database import get_connection, utc_now_iso
from app.services.text_cleaner import clean_text_conservatively, detect_repeated_headers_footers

logger = logging.getLogger("pagesage.ingestion")


def _process_memory_mb() -> float | None:
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _score_text_quality(text: str, *, has_images: bool) -> dict[str, Any]:
    """Compute simple, transparent quality metrics to decide if OCR is needed."""
    stripped = text.strip()
    char_count = len(stripped)
    words = [w for w in stripped.split() if any(ch.isalnum() for ch in w)]
    word_count = len(words)
    replacement_count = stripped.count("\ufffd")
    replacement_ratio = (replacement_count / char_count) if char_count > 0 else 0.0

    needs_ocr = False
    reason: str | None = None
    if has_images and char_count < 40:
        needs_ocr = True
        reason = "Page contains image(s) with very little selectable text (likely scanned)."
    elif char_count > 0 and replacement_ratio > 0.05:
        needs_ocr = True
        reason = f"High replacement-character ratio ({replacement_ratio:.1%}); font encoding may be broken."

    return {
        "char_count": char_count,
        "word_count": word_count,
        "replacement_char_ratio": round(replacement_ratio, 4),
        "needs_ocr": needs_ocr,
        "ocr_reason": reason,
    }


def _rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Format table headers and rows into a clean GitHub-flavored Markdown table."""
    if not headers and not rows:
        return ""
    col_count = max([len(headers)] + [len(r) for r in rows])
    norm_headers = [h.replace("\n", " ").replace("|", "\\|").strip() for h in headers]
    while len(norm_headers) < col_count:
        norm_headers.append("")

    sep = ["---"] * col_count
    lines = [
        "| " + " | ".join(norm_headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        norm_row = [str(cell).replace("\n", " ").replace("|", "\\|").strip() for cell in row]
        while len(norm_row) < col_count:
            norm_row.append("")
        lines.append("| " + " | ".join(norm_row[:col_count]) + " |")
    return "\n".join(lines)


def _extract_tables_from_page(page: Any, page_number: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract structured tables from a single PyMuPDF page safely."""
    extracted: list[dict[str, Any]] = []
    warnings: list[str] = []

    if not hasattr(page, "find_tables"):
        return extracted, warnings

    try:
        table_finder = page.find_tables()
        raw_tables = getattr(table_finder, "tables", None) or []
    except Exception as exc:
        warnings.append(f"Table detection failed on page {page_number} ({type(exc).__name__}).")
        return extracted, warnings

    for idx, table in enumerate(raw_tables, start=1):
        try:
            matrix = table.extract() or []
            if len(matrix) < 2:
                continue
            headers = [str(c or "").strip() for c in matrix[0]]
            rows = [[str(c or "").strip() for c in r] for r in matrix[1:]]
            col_lengths = {len(r) for r in matrix}
            table_warnings: list[str] = []
            is_reliable = True
            if len(col_lengths) > 1:
                is_reliable = False
                table_warnings.append("Inconsistent column counts detected (possible merged cells).")
            if any(not h for h in headers):
                table_warnings.append("One or more table header cells were empty.")

            bbox = [round(float(v), 2) for v in table.bbox] if getattr(table, "bbox", None) else []
            extracted.append(
                {
                    "table_id": f"p{page_number}_t{idx}",
                    "page_number": page_number,
                    "bbox": bbox,
                    "extraction_method": "pymupdf_find_tables",
                    "headers": headers,
                    "rows": rows,
                    "markdown": _rows_to_markdown(headers, rows),
                    "continuation_candidate": False,
                    "is_reliable": is_reliable,
                    "warnings": table_warnings,
                }
            )
            warnings.extend(table_warnings)
        except Exception as exc:
            warnings.append(f"Failed parsing table {idx} on page {page_number} ({type(exc).__name__}).")

    return extracted, warnings


def _run_page_ocr(page: Any, cfg: Settings) -> tuple[str, float | None, str | None]:
    """
    Attempt Tesseract OCR on a single rendered page.

    Returns `(ocr_text, mean_confidence, warning_message)`.
    Never fakes OCR accuracy — returns honest warning if Tesseract is missing.
    """
    try:
        import pytesseract  # type: ignore
        from PIL import Image, ImageOps  # type: ignore
    except Exception as exc:
        return "", None, f"OCR libraries unavailable ({type(exc).__name__})."

    resolved_cmd = resolve_tesseract_cmd(cfg.tesseract_cmd)
    if not resolved_cmd:
        return (
            "",
            None,
            "Page appears scanned/garbled, but Tesseract OCR is not installed on this system.",
        )
    pytesseract.pytesseract.tesseract_cmd = resolved_cmd

    pix = None
    pil_img = None
    try:
        dpi = min(cfg.ocr_dpi, cfg.ocr_max_dpi)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        gray = ImageOps.grayscale(pil_img)

        data = pytesseract.image_to_data(
            gray,
            lang=cfg.ocr_languages,
            output_type=pytesseract.Output.DICT,
        )
        words: list[str] = []
        confs: list[float] = []
        for word, conf in zip(data.get("text", []), data.get("conf", [])):
            cleaned = str(word).strip()
            try:
                cval = float(conf)
            except Exception:
                cval = -1.0
            if cleaned:
                words.append(cleaned)
                if cval >= 0:
                    confs.append(cval)

        text = " ".join(words).strip()
        mean_conf = round(sum(confs) / len(confs), 2) if confs else None
        warning = None
        if not text:
            warning = "Tesseract OCR produced no readable text for this page."
        elif mean_conf is not None and mean_conf < cfg.ocr_confidence_threshold:
            warning = f"Low OCR confidence ({mean_conf:.1f}%). Please verify text manually."
        return text, mean_conf, warning
    except Exception as exc:
        return "", None, f"Tesseract OCR failed ({type(exc).__name__})."
    finally:
        if pil_img is not None:
            pil_img.close()
        del pix


def _extract_markdown_for_page(pdf_path: Path, zero_based_idx: int) -> str:
    """Optional PyMuPDF4LLM Markdown extraction for a single page (headings/lists/tables)."""
    try:
        import pymupdf4llm  # type: ignore

        md = pymupdf4llm.to_markdown(str(pdf_path), pages=[zero_based_idx])
        return md.strip() if isinstance(md, str) else ""
    except Exception:
        return ""


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    """Write JSON to a temp file then atomically replace `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(str(tmp_path), str(target_path))


def ingest_pdf_document(
    *,
    document_id: str,
    original_filename: str,
    stored_filename: str,
    file_hash: str,
    file_size_bytes: int,
    pdf_path: Path,
    cfg: Settings,
    initial_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """
    Register a validated PDF in SQLite, extract every page (text + tables +
    optional OCR fallback), save structured JSON, and update SQLite metadata.
    """
    import pymupdf  # type: ignore

    started = time.perf_counter()
    now = utc_now_iso()
    doc_warnings: list[str] = list(initial_warnings or [])

    # Step 1: Register document row as `extracting`
    with get_connection(cfg.db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, total_pages, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 0, 'extracting', ?, ?)
            """,
            (document_id, original_filename, stored_filename, file_hash, file_size_bytes, now, now),
        )

    pages_out: list[dict[str, Any]] = []
    native_pages = 0
    ocr_pages = 0
    hybrid_pages = 0
    total_tables = 0
    total_images = 0

    try:
        with pymupdf.open(str(pdf_path)) as doc:
            total_pages = int(len(doc))
            pdf_meta = doc.metadata or {}

            for idx in range(total_pages):
                page_number = idx + 1
                page = doc[idx]
                rotation = int(getattr(page, "rotation", 0) or 0)
                page_warnings: list[str] = []

                # Extract images count / refs metadata (lightweight Phase 2 summary)
                raw_images = page.get_images(full=True) or []
                image_count = len(raw_images)
                total_images += image_count

                # Extract native selectable text
                raw_text = page.get_text("text") or ""
                quality = _score_text_quality(raw_text, has_images=image_count > 0)

                extraction_method = "pymupdf"
                ocr_triggered = False
                ocr_confidence: float | None = None
                effective_raw = raw_text

                if quality["needs_ocr"]:
                    ocr_triggered = True
                    ocr_text, ocr_confidence, ocr_warn = _run_page_ocr(page, cfg)
                    if quality["ocr_reason"]:
                        page_warnings.append(quality["ocr_reason"])
                    if ocr_warn:
                        page_warnings.append(ocr_warn)
                    if ocr_text:
                        if quality["char_count"] < 40:
                            effective_raw = ocr_text
                            extraction_method = "tesseract"
                            ocr_pages += 1
                        else:
                            effective_raw = f"{raw_text.strip()}\n\n{ocr_text}"
                            extraction_method = "hybrid"
                            hybrid_pages += 1
                    else:
                        native_pages += 1
                else:
                    native_pages += 1

                # Extract structured tables
                tables, table_warnings = _extract_tables_from_page(page, page_number)
                total_tables += len(tables)
                page_warnings.extend(table_warnings)

                # Optional structured Markdown via PyMuPDF4LLM (for digital pages)
                structured_md = ""
                if cfg.enable_pymupdf4llm_eval and extraction_method != "tesseract":
                    structured_md = _extract_markdown_for_page(pdf_path, idx)

                cleaned_text = clean_text_conservatively(effective_raw)
                if not structured_md:
                    structured_md = cleaned_text

                pages_out.append(
                    {
                        "page_number": page_number,
                        "rotation_degrees": rotation,
                        "extraction_method": extraction_method,
                        "raw_content": effective_raw,
                        "cleaned_content": cleaned_text,
                        "structured_content": structured_md,
                        "quality_metrics": {
                            "char_count": len(cleaned_text),
                            "word_count": len(cleaned_text.split()),
                            "replacement_char_ratio": quality["replacement_char_ratio"],
                            "ocr_triggered": ocr_triggered,
                            "ocr_confidence": ocr_confidence,
                        },
                        "tables": tables,
                        "images": [],
                        "image_ref_count": image_count,
                        "warnings": page_warnings,
                    }
                )

        # Flag repeated header/footer candidates transparently (never blind-delete)
        repeated_hf = detect_repeated_headers_footers([p["cleaned_content"] for p in pages_out])

        all_warning_rows: list[tuple[str, int | None, str, str, str]] = []
        ts_now = utc_now_iso()
        for msg in doc_warnings:
            all_warning_rows.append((document_id, None, "validation", msg, ts_now))
        for p in pages_out:
            for msg in p["warnings"]:
                all_warning_rows.append((document_id, p["page_number"], "extraction", msg, ts_now))

        warning_count = len(all_warning_rows)
        status = "extracted_with_warnings" if warning_count > 0 else "extracted"
        duration_ms = int((time.perf_counter() - started) * 1000)
        peak_mem = _process_memory_mb()

        metadata_dict = {
            "title": str(pdf_meta.get("title") or "").strip(),
            "author": str(pdf_meta.get("author") or "").strip(),
            "subject": str(pdf_meta.get("subject") or "").strip(),
            "creator": str(pdf_meta.get("creator") or "").strip(),
            "is_encrypted": False,
            "detected_headers_footers": repeated_hf,
        }

        document_json: dict[str, Any] = {
            "schema_version": "1.0",
            "document_id": document_id,
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "file_hash": file_hash,
            "file_size_bytes": file_size_bytes,
            "total_pages": total_pages,
            "processing_status": status,
            "created_at": now,
            "processed_at": ts_now,
            "processing_duration_ms": duration_ms,
            "peak_memory_mb": peak_mem,
            "metadata": metadata_dict,
            "summary": {
                "native_pages": native_pages,
                "ocr_pages": ocr_pages,
                "hybrid_pages": hybrid_pages,
                "table_count": total_tables,
                "image_ref_count": total_images,
                "warning_count": warning_count,
            },
            "pages": pages_out,
            "warnings": doc_warnings,
        }

        # Atomic JSON write to data/processed/<doc_id>.json
        json_path = cfg.processed_dir / f"{document_id}.json"
        _write_json_atomic(json_path, document_json)

        # Sync SQLite tables atomically
        with get_connection(cfg.db_path) as conn:
            conn.execute(
                """
                UPDATE documents
                SET total_pages = ?,
                    processing_status = ?,
                    native_pages = ?,
                    ocr_pages = ?,
                    hybrid_pages = ?,
                    table_count = ?,
                    image_count = ?,
                    warning_count = ?,
                    processing_duration_ms = ?,
                    peak_memory_mb = ?,
                    metadata_json = ?,
                    processed_at = ?,
                    updated_at = ?
                WHERE document_id = ?
                """,
                (
                    total_pages,
                    status,
                    native_pages,
                    ocr_pages,
                    hybrid_pages,
                    total_tables,
                    total_images,
                    warning_count,
                    duration_ms,
                    peak_mem,
                    json.dumps(metadata_dict, ensure_ascii=False),
                    ts_now,
                    ts_now,
                    document_id,
                ),
            )
            conn.executemany(
                """
                INSERT INTO pages (
                    document_id, page_number, rotation_degrees, extraction_method,
                    char_count, word_count, ocr_triggered, ocr_confidence,
                    table_count, image_count, warning_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        p["page_number"],
                        p["rotation_degrees"],
                        p["extraction_method"],
                        p["quality_metrics"]["char_count"],
                        p["quality_metrics"]["word_count"],
                        1 if p["quality_metrics"]["ocr_triggered"] else 0,
                        p["quality_metrics"]["ocr_confidence"],
                        len(p["tables"]),
                        p["image_ref_count"],
                        len(p["warnings"]),
                    )
                    for p in pages_out
                ],
            )
            if all_warning_rows:
                conn.executemany(
                    """
                    INSERT INTO warnings (document_id, page_number, stage, message, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    all_warning_rows,
                )

        return document_json

    except Exception as exc:
        logger.exception("PDF ingestion failed for '%s': %s", document_id, type(exc).__name__)
        with get_connection(cfg.db_path) as conn:
            conn.execute(
                """
                UPDATE documents
                SET processing_status = 'failed',
                    error_message = ?,
                    updated_at = ?
                WHERE document_id = ?
                """,
                (f"Extraction failed ({type(exc).__name__}).", utc_now_iso(), document_id),
            )
        raise
