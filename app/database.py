"""
Purpose: SQLite metadata database setup and low-level helpers for PageSage AI.

SQLite is Python's built-in file-based database. It keeps document metadata,
page extraction summaries, image references, and warnings fast to query while
full extracted text/tables live in standardized JSON files inside `data/processed/`.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator


def utc_now_iso() -> str:
    """Return current UTC time formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """
    Open a short-lived SQLite connection with safe defaults.

    - `row_factory = sqlite3.Row` lets us read columns by name.
    - `PRAGMA foreign_keys = ON` enforces cascading deletes from `documents`
      to `pages`, `images`, and `warnings`.
    - `timeout=10.0` waits briefly if another request is writing.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_definition: str,
) -> None:
    """
    Add a column to an existing SQLite table only if it is missing.

    Why: Additive migrations preserve existing uploaded document records
    instead of dropping and recreating the database when new phases add fields.
    """
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    existing_columns = {row["name"] for row in rows}
    if column_name not in existing_columns:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition};")


def init_db(db_path: Path) -> None:
    """Create database tables if missing and apply safe additive Phase 3 migrations."""
    with get_connection(db_path) as conn:
        # WAL mode improves concurrent read/write safety on local disk.
        conn.execute("PRAGMA journal_mode = WAL;")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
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

            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                rotation_degrees INTEGER NOT NULL DEFAULT 0,
                extraction_method TEXT NOT NULL,
                char_count INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                ocr_triggered INTEGER NOT NULL DEFAULT 0,
                ocr_confidence REAL,
                table_count INTEGER NOT NULL DEFAULT 0,
                image_count INTEGER NOT NULL DEFAULT 0,
                warning_count INTEGER NOT NULL DEFAULT 0,
                UNIQUE(document_id, page_number),
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                relative_ref TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                caption_nearby TEXT,
                visual_type TEXT NOT NULL,
                ocr_confidence REAL,
                visual_analysis_performed INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (document_id, image_id),
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS warnings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                page_number INTEGER,
                stage TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );

            -- Phase 3 lightweight chunk catalog (NO large embedding vectors stored in SQLite).
            -- Supports accurate chunk counts, deletion tracking, and Phase 4 BM25 rebuilding.
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                page_range TEXT NOT NULL,
                section_heading TEXT NOT NULL DEFAULT '',
                content_type TEXT NOT NULL DEFAULT 'text',
                extraction_method TEXT NOT NULL DEFAULT 'unknown',
                token_count INTEGER NOT NULL DEFAULT 0,
                text_preview TEXT NOT NULL DEFAULT '',
                embedding_status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                UNIQUE(document_id, chunk_index),
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
            CREATE INDEX IF NOT EXISTS idx_pages_doc ON pages(document_id);
            CREATE INDEX IF NOT EXISTS idx_warnings_doc ON warnings(document_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);

            -- Phase 7: Persistent chat conversations & messages (never mixed across threads)
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Conversation',
                document_ids_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'success',
                insufficient_evidence INTEGER NOT NULL DEFAULT 0,
                citations_json TEXT,
                invalid_citations_json TEXT,
                timings_json TEXT,
                retrieval_json TEXT,
                generation_json TEXT,
                warnings_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );

            -- Phase 7: Validated mutable runtime settings (NO secrets or paths stored here)
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            -- Phase 7: Real measured request timings for lightweight monitoring
            CREATE TABLE IF NOT EXISTS request_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                endpoint TEXT NOT NULL,
                retrieval_mode TEXT,
                reranked INTEGER NOT NULL DEFAULT 0,
                retrieval_ms REAL,
                context_ms REAL,
                generation_ms REAL,
                total_ms REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, message_id);
            CREATE INDEX IF NOT EXISTS idx_metrics_created ON request_metrics(id DESC);
            """
        )

        # Additive Phase 3 columns on existing `documents` table (idempotent)
        _ensure_column(conn, "documents", "chunk_count", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "documents", "stored_embedding_count", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "documents", "embedding_model", "TEXT")
        _ensure_column(conn, "documents", "embedding_version", "TEXT")
        _ensure_column(conn, "documents", "embedding_duration_ms", "INTEGER")
        _ensure_column(conn, "documents", "deletion_status", "TEXT")


def recover_interrupted_jobs(db_path: Path) -> int:
    """
    Recover documents stuck in transient states after a server stop or crash.

    - In-flight ingestion states (`processing`, `extracting`, `chunking`,
      `embedding`, `storing`) become `failed`.
    - Interrupted deletion (`deleting`) becomes `cleanup_failed` so partial
      deletions are visible and never silently reported as complete.
    """
    now = utc_now_iso()
    ingest_msg = "Server stopped or restarted during processing. Please delete and re-upload."
    delete_msg = "Server stopped during deletion. Please retry cleanup to remove leftover data."
    with get_connection(db_path) as conn:
        ingest_cursor = conn.execute(
            """
            UPDATE documents
            SET processing_status = 'failed',
                error_message = ?,
                updated_at = ?
            WHERE processing_status IN ('processing', 'extracting', 'chunking', 'embedding', 'storing')
            """,
            (ingest_msg, now),
        )
        delete_cursor = conn.execute(
            """
            UPDATE documents
            SET processing_status = 'cleanup_failed',
                deletion_status = 'cleanup_failed',
                error_message = ?,
                updated_at = ?
            WHERE processing_status = 'deleting'
            """,
            (delete_msg, now),
        )
        return ingest_cursor.rowcount + delete_cursor.rowcount


def check_db_health(db_path: Path) -> dict[str, Any]:
    """Run a lightweight connectivity check and return document count."""
    with get_connection(db_path) as conn:
        conn.execute("SELECT 1;").fetchone()
        row = conn.execute("SELECT COUNT(*) AS total FROM documents;").fetchone()
        return {
            "status": "ok",
            "document_count": int(row["total"]) if row else 0,
        }
