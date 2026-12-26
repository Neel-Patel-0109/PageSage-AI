"""
Purpose: Unit tests for Phase 3 Step 1 — Structure-aware chunker, ChromaDB
metadata validation, and additive SQLite migrations/recovery.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.database import get_connection, init_db, recover_interrupted_jobs
from app.services.chunker import chunk_document, estimate_tokens


def _make_doc(pages: list[dict], *, doc_id: str = "doc_test", filename: str = "Notes.pdf") -> dict:
    return {
        "document_id": doc_id,
        "original_filename": filename,
        "metadata": {"subject": "AI"},
        "pages": pages,
    }


def test_empty_and_whitespace_pages_produce_no_chunks() -> None:
    doc = _make_doc(
        [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "   \n\n  "},
            {"page_number": 2, "extraction_method": "pymupdf", "raw_content": ""},
        ]
    )
    assert chunk_document(doc) == []
    assert chunk_document(_make_doc([])) == []


def test_missing_document_id_and_bad_page_number_raise() -> None:
    with pytest.raises(ValueError, match="document_id"):
        chunk_document({"pages": []})

    with pytest.raises(ValueError, match="page_number"):
        chunk_document(_make_doc([{"page_number": 0, "cleaned_content": "Hello"}]))


def test_short_standalone_page_and_chroma_metadata_types() -> None:
    doc = _make_doc(
        [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Short intro."}]
    )
    chunks = chunk_document(doc, min_tokens=40)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "doc_test_chunk_0001"
    assert chunks[0].page_number == 1
    assert chunks[0].page_range == "1"
    assert chunks[0].subject == "AI"

    meta = chunks[0].to_chroma_metadata(
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=1024,
        normalized=True,
    )
    # ChromaDB only permits scalar str/int/float/bool values (never None or nested dicts)
    for key, value in meta.items():
        assert isinstance(value, (str, int, float, bool)), f"Bad metadata type for {key}: {type(value)}"


def test_headings_preserve_section_context_and_split_topics() -> None:
    intro_body = " ".join(["Supervised learning maps inputs to labeled outputs."] * 14)
    eval_body = " ".join(["Precision and recall measure classification quality."] * 14)
    doc = _make_doc(
        [
            {
                "page_number": 2,
                "extraction_method": "pymupdf4llm",
                "structured_content": f"# Supervised Learning\n\n{intro_body}\n\n## Model Evaluation\n\n{eval_body}",
            }
        ]
    )
    chunks = chunk_document(doc, target_tokens=150, overlap_tokens=20, min_tokens=20, max_tokens=220)
    assert len(chunks) >= 2
    assert any(c.section_heading == "Supervised Learning" for c in chunks)
    assert any(c.section_heading == "Model Evaluation" for c in chunks)
    assert all(c.page_number == 2 for c in chunks)


def test_long_document_splits_with_overlap() -> None:
    paragraph = " ".join(f"Sentence number {i} explains vector databases clearly." for i in range(1, 90))
    doc = _make_doc(
        [{"page_number": 4, "extraction_method": "pymupdf", "cleaned_content": paragraph}]
    )
    chunks = chunk_document(doc, target_tokens=120, overlap_tokens=25, min_tokens=20, max_tokens=160)
    assert len(chunks) >= 4
    # Sequential chunk IDs and exact page preservation
    assert [c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.page_number == 4 for c in chunks)
    assert all(c.token_count <= 160 for c in chunks)
    # Verify consecutive chunks share trailing overlap words
    overlap_words = set(chunks[0].text.split()[-8:])
    assert overlap_words & set(chunks[1].text.split()[:15])


def test_table_chunks_keep_headers_when_split() -> None:
    header = "| Department | Employees | Annual Leave |"
    sep = "| --- | ---: | ---: |"
    rows = [f"| Dept_{i} | {10 + i} | {15 + (i % 5)} days |" for i in range(1, 35)]
    table_md = "\n".join([header, sep] + rows)

    doc = _make_doc(
        [
            {
                "page_number": 3,
                "extraction_method": "pymupdf",
                "structured_content": "# HR Policy",
                "tables": [
                    {
                        "table_id": "p3_t1",
                        "extraction_method": "pymupdf_find_tables",
                        "markdown": table_md,
                    }
                ],
            }
        ]
    )
    chunks = chunk_document(doc, target_tokens=120, overlap_tokens=20, min_tokens=10, max_tokens=150)
    table_chunks = [c for c in chunks if c.content_type == "table"]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert header in tc.text
        assert sep in tc.text
        assert tc.page_number == 3
        assert tc.section_heading == "HR Policy"
        assert tc.extraction_method == "pymupdf_find_tables"


def test_unicode_multilingual_math_and_ocr_tagging_preserved() -> None:
    text = "ગુજરાતી લખાણ અને हिंदी पाठ. Fee: ₹1,500 (18% GST). Formula: E = ∑ √x ≈ 3.14"
    doc = _make_doc(
        [{"page_number": 5, "extraction_method": "tesseract", "cleaned_content": text}]
    )
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].content_type == "ocr"
    assert chunks[0].page_number == 5
    for token in ("ગુજરાતી", "हिंदी", "₹1,500", "18%", "∑", "√x", "≈"):
        assert token in chunks[0].text
    assert estimate_tokens(text) > 0


def test_additive_sqlite_migration_preserves_existing_rows_and_recovers_deleting(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_pagesage.db"
    # Simulate an older Step 1 `documents` table without Phase 3 columns
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            original_filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL,
            file_hash TEXT NOT NULL UNIQUE,
            file_size_bytes INTEGER NOT NULL,
            total_pages INTEGER NOT NULL DEFAULT 0,
            processing_status TEXT NOT NULL,
            native_pages INTEGER NOT NULL DEFAULT 0,
            ocr_pages INTEGER NOT NULL DEFAULT 0,
            hybrid_pages INTEGER NOT NULL DEFAULT 0,
            table_count INTEGER NOT NULL DEFAULT 0,
            image_count INTEGER NOT NULL DEFAULT 0,
            warning_count INTEGER NOT NULL DEFAULT 0,
            processing_duration_ms INTEGER,
            peak_memory_mb REAL,
            error_message TEXT,
            metadata_json TEXT,
            created_at TEXT NOT NULL,
            processed_at TEXT,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO documents (
            document_id, original_filename, stored_filename, file_hash,
            file_size_bytes, processing_status, created_at, updated_at
        ) VALUES ('doc_old', 'old.pdf', 'doc_old.pdf', 'hash1', 123, 'completed', '2026-12-25', '2026-12-25')
        """
    )
    conn.execute(
        """
        INSERT INTO documents (
            document_id, original_filename, stored_filename, file_hash,
            file_size_bytes, processing_status, created_at, updated_at
        ) VALUES ('doc_del', 'del.pdf', 'doc_del.pdf', 'hash2', 123, 'deleting', '2026-12-25', '2026-12-25')
        """
    )
    conn.execute(
        """
        INSERT INTO documents (
            document_id, original_filename, stored_filename, file_hash,
            file_size_bytes, processing_status, created_at, updated_at
        ) VALUES ('doc_emb', 'emb.pdf', 'doc_emb.pdf', 'hash3', 123, 'embedding', '2026-12-25', '2026-12-25')
        """
    )
    conn.commit()
    conn.close()

    # Run Phase 3 additive migration twice to prove idempotency
    init_db(db_path)
    init_db(db_path)

    with get_connection(db_path) as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(documents);").fetchall()}
        assert {"chunk_count", "stored_embedding_count", "embedding_model", "embedding_version", "deletion_status"} <= cols
        tables = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        assert "chunks" in tables
        old_row = c.execute("SELECT processing_status, chunk_count FROM documents WHERE document_id='doc_old'").fetchone()
        assert old_row["processing_status"] == "completed"
        assert old_row["chunk_count"] == 0

    recovered = recover_interrupted_jobs(db_path)
    assert recovered == 2

    with get_connection(db_path) as c:
        del_row = c.execute("SELECT processing_status, deletion_status FROM documents WHERE document_id='doc_del'").fetchone()
        emb_row = c.execute("SELECT processing_status FROM documents WHERE document_id='doc_emb'").fetchone()
        assert del_row["processing_status"] == "cleanup_failed"
        assert del_row["deletion_status"] == "cleanup_failed"
        assert emb_row["processing_status"] == "failed"


def test_contextual_hierarchy_ignores_python_comments_and_deduplicates_tables() -> None:
    prose_p1 = (
        "Part 2: Input Widgets & Interactivity\n"
        "Topics Covered\n"
        "- Date/time inputs and file uploader\n\n"
        "Example 6: Date, Time & File Uploader (06_date_time_file.py)\n"
        "import streamlit as st\n"
        "# Main content – using columns\n\n"
        "col1, col2 = st.columns([1, 2])\n"
        "uploaded = st.file_uploader('Upload CSV', type=['csv'])\n"
    )
    doc = _make_doc(
        [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": prose_p1},
            {
                "page_number": 2,
                "extraction_method": "pymupdf",
                "cleaned_content": (
                    "Sr No | Question | Answer | Marks | OptionA | OptionB | OptionC | OptionD\n"
                    "1 | Python comment character | Hash symbol | 1 | slash | doubleslash | pipe | hash\n"
                    "2 | Streamlit sidebar widget | st.sidebar | 1 | side | bar | panel | drawer\n"
                ),
                "tables": [
                    {
                        "table_id": "p2_t1",
                        "extraction_method": "pymupdf_find_tables",
                        "markdown": (
                            "| Sr No | Question | Answer | Marks | OptionA | OptionB | OptionC | OptionD |\n"
                            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
                            "| 1 | Python comment character | Hash symbol | 1 | slash | doubleslash | pipe | hash |\n"
                            "| 2 | Streamlit sidebar widget | st.sidebar | 1 | side | bar | panel | drawer |\n"
                        ),
                    }
                ],
            },
        ],
        filename="Unit-10_Streamlit_Notes.pdf",
    )
    chunks = chunk_document(doc, target_tokens=500, overlap_tokens=75, min_tokens=40, max_tokens=650)
    ex6_chunks = [c for c in chunks if "Example 6" in c.section_heading]
    assert ex6_chunks, f"Expected Example 6 heading in {[c.section_heading for c in chunks]}"
    assert "Part 2: Input Widgets & Interactivity > Example 6:" in ex6_chunks[0].section_heading
    assert "Main content" not in ex6_chunks[0].section_heading
    assert "[Document: Unit-10_Streamlit_Notes.pdf | Part 2: Input Widgets & Interactivity > Example 6:" in ex6_chunks[0].text
    # Duplicate table on page 2 should NOT be emitted a second time
    assert [c for c in chunks if c.content_type == "table"] == []
