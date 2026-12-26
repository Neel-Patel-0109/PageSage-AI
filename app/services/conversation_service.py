"""
Purpose: Lightweight SQLite persistence helpers for Phase 7 conversations,
messages, validated runtime settings, and real request timing metrics.

Why this lives in SQLite (no new database):
Reuses the existing WAL-mode `data/pagesage.db` connection manager with
`PRAGMA foreign_keys = ON` so deleting a conversation cascades cleanly to its
messages without ever touching uploaded PDFs or ChromaDB.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Sequence

from app.config import Settings
from app.database import get_connection, utc_now_iso

# Explicit allowlist of safe mutable runtime settings (NO secrets/paths/model names)
ALLOWED_SETTINGS_KEYS = (
    "dense_candidate_k",
    "bm25_candidate_k",
    "retrieval_top_k",
    "rrf_k",
    "context_window",
    "generation_temperature",
    "max_output_tokens",
    "reranker_enabled",
    "reranker_candidate_k",
)


def _new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex[:12]}"


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _auto_title(text: str, max_len: int = 56) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "New Conversation"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Conversations & Messages
# ---------------------------------------------------------------------------


def create_conversation(
    db_path: Path,
    *,
    title: str = "New Conversation",
    document_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create an isolated persistent chat conversation record."""
    conv_id = _new_conversation_id()
    now = utc_now_iso()
    clean_title = _auto_title(title) if title and title.strip() else "New Conversation"
    clean_docs = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO conversations (conversation_id, title, document_ids_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (conv_id, clean_title, json.dumps(clean_docs) if clean_docs else None, now, now),
        )
    return {
        "conversation_id": conv_id,
        "title": clean_title,
        "document_ids": clean_docs,
        "message_count": 0,
        "created_at": now,
        "updated_at": now,
    }


def list_conversations(db_path: Path) -> list[dict[str, Any]]:
    """List saved conversations newest-updated first with real message counts."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.conversation_id, c.title, c.document_ids_json,
                c.created_at, c.updated_at,
                COUNT(m.message_id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.conversation_id
            GROUP BY c.conversation_id
            ORDER BY c.updated_at DESC, c.created_at DESC
            """
        ).fetchall()
    return [
        {
            "conversation_id": str(r["conversation_id"]),
            "title": str(r["title"]),
            "document_ids": _safe_json_loads(r["document_ids_json"], []),
            "message_count": int(r["message_count"] or 0),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]


def get_conversation_with_messages(db_path: Path, conversation_id: str) -> dict[str, Any] | None:
    """Return one conversation and its ordered messages, or None if missing."""
    clean_id = (conversation_id or "").strip()
    if not clean_id:
        return None
    with get_connection(db_path) as conn:
        conv_row = conn.execute(
            "SELECT * FROM conversations WHERE conversation_id = ?",
            (clean_id,),
        ).fetchone()
        if conv_row is None:
            return None
        msg_rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY message_id ASC",
            (clean_id,),
        ).fetchall()

    messages = [
        {
            "message_id": int(m["message_id"]),
            "conversation_id": str(m["conversation_id"]),
            "role": str(m["role"]),
            "content": str(m["content"]),
            "status": str(m["status"]),
            "insufficient_evidence": bool(m["insufficient_evidence"]),
            "citations": _safe_json_loads(m["citations_json"], []),
            "invalid_citation_labels": _safe_json_loads(m["invalid_citations_json"], []),
            "timings": _safe_json_loads(m["timings_json"], None),
            "retrieval": _safe_json_loads(m["retrieval_json"], None),
            "generation": _safe_json_loads(m["generation_json"], None),
            "warnings": _safe_json_loads(m["warnings_json"], []),
            "created_at": str(m["created_at"]),
        }
        for m in msg_rows
    ]
    return {
        "conversation_id": str(conv_row["conversation_id"]),
        "title": str(conv_row["title"]),
        "document_ids": _safe_json_loads(conv_row["document_ids_json"], []),
        "message_count": len(messages),
        "created_at": str(conv_row["created_at"]),
        "updated_at": str(conv_row["updated_at"]),
        "messages": messages,
    }


def delete_conversation(db_path: Path, conversation_id: str) -> bool:
    """Delete one conversation and cascade-delete its messages. Returns True if deleted."""
    clean_id = (conversation_id or "").strip()
    if not clean_id:
        return False
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (clean_id,))
        return cursor.rowcount > 0


def append_message(
    db_path: Path,
    *,
    conversation_id: str,
    role: str,
    content: str,
    status: str = "success",
    insufficient_evidence: bool = False,
    citations: list[dict[str, Any]] | None = None,
    invalid_citation_labels: list[str] | None = None,
    timings: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    generation: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    document_ids: Sequence[str] | None = None,
) -> int:
    """Append one message to an existing conversation and update title/timestamp."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conv_row = conn.execute(
            "SELECT title, document_ids_json FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if conv_row is None:
            raise LookupError(f"Conversation '{conversation_id}' not found.")

        cursor = conn.execute(
            """
            INSERT INTO messages (
                conversation_id, role, content, status, insufficient_evidence,
                citations_json, invalid_citations_json, timings_json,
                retrieval_json, generation_json, warnings_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                status,
                1 if insufficient_evidence else 0,
                json.dumps(citations) if citations is not None else None,
                json.dumps(invalid_citation_labels) if invalid_citation_labels is not None else None,
                json.dumps(timings) if timings is not None else None,
                json.dumps(retrieval) if retrieval is not None else None,
                json.dumps(generation) if generation is not None else None,
                json.dumps(warnings) if warnings is not None else None,
                now,
            ),
        )
        new_title = str(conv_row["title"])
        if role == "user" and new_title == "New Conversation":
            new_title = _auto_title(content)

        doc_json = conv_row["document_ids_json"]
        if document_ids is not None:
            clean_docs = [str(d).strip() for d in document_ids if str(d).strip()]
            doc_json = json.dumps(clean_docs) if clean_docs else None

        conn.execute(
            """
            UPDATE conversations
            SET title = ?, document_ids_json = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (new_title, doc_json, now, conversation_id),
        )
        return int(cursor.lastrowid)


# ---------------------------------------------------------------------------
# Validated Mutable Runtime Settings
# ---------------------------------------------------------------------------


def get_effective_settings(db_path: Path, cfg: Settings) -> dict[str, Any]:
    """Merge safe SQLite overrides over `.env` defaults (no secrets/paths)."""
    defaults: dict[str, Any] = {
        "dense_candidate_k": cfg.dense_candidate_k,
        "bm25_candidate_k": cfg.bm25_candidate_k,
        "retrieval_top_k": cfg.retrieval_top_k,
        "rrf_k": cfg.rrf_k,
        "context_window": cfg.context_window,
        "generation_temperature": cfg.generation_temperature,
        "max_output_tokens": cfg.max_output_tokens,
        "reranker_enabled": cfg.reranker_enabled,
        "reranker_candidate_k": cfg.reranker_candidate_k,
    }
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        for r in rows:
            key = str(r["key"])
            if key in defaults:
                defaults[key] = _safe_json_loads(r["value_json"], defaults[key])
    except Exception:
        pass
    return defaults


def update_app_settings(db_path: Path, cfg: Settings, updates: dict[str, Any]) -> dict[str, Any]:
    """Validate and persist allowed runtime settings in SQLite."""
    now = utc_now_iso()
    clean_updates = {k: v for k, v in updates.items() if k in ALLOWED_SETTINGS_KEYS and v is not None}
    if clean_updates:
        with get_connection(db_path) as conn:
            for key, val in clean_updates.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(val), now),
                )
    return get_effective_settings(db_path, cfg)


# ---------------------------------------------------------------------------
# Lightweight Real Request Monitoring
# ---------------------------------------------------------------------------


def record_request_metric(
    db_path: Path,
    *,
    endpoint: str,
    retrieval_mode: str | None = None,
    reranked: bool = False,
    retrieval_ms: float | None = None,
    context_ms: float | None = None,
    generation_ms: float | None = None,
    total_ms: float = 0.0,
    status: str = "success",
) -> None:
    """Persist one real measured timing row (best-effort, never breaks user requests)."""
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO request_metrics (
                    endpoint, retrieval_mode, reranked, retrieval_ms,
                    context_ms, generation_ms, total_ms, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    endpoint,
                    retrieval_mode,
                    1 if reranked else 0,
                    retrieval_ms,
                    context_ms,
                    generation_ms,
                    round(float(total_ms), 2),
                    status,
                    utc_now_iso(),
                ),
            )
    except Exception:
        pass


def get_monitoring_summary(db_path: Path) -> dict[str, Any]:
    """Return real document counts, recent activity, and measured request latency averages."""
    with get_connection(db_path) as conn:
        status_rows = conn.execute(
            "SELECT processing_status, COUNT(*) AS cnt FROM documents GROUP BY processing_status"
        ).fetchall()
        totals_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_documents,
                COALESCE(SUM(total_pages), 0) AS total_pages,
                COALESCE(SUM(stored_embedding_count), 0) AS total_embeddings,
                COALESCE(SUM(chunk_count), 0) AS total_chunks
            FROM documents
            """
        ).fetchone()
        conv_row = conn.execute("SELECT COUNT(*) AS cnt FROM conversations").fetchone()
        msg_row = conn.execute("SELECT COUNT(*) AS cnt FROM messages").fetchone()
        recent_docs = conn.execute(
            """
            SELECT document_id, original_filename, processing_status, total_pages, updated_at
            FROM documents ORDER BY updated_at DESC LIMIT 6
            """
        ).fetchall()
        avg_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                AVG(retrieval_ms) AS avg_retrieval_ms,
                AVG(context_ms) AS avg_context_ms,
                AVG(generation_ms) AS avg_generation_ms,
                AVG(total_ms) AS avg_total_ms
            FROM request_metrics
            WHERE endpoint = '/api/chat/ask'
            """
        ).fetchone()
        recent_metrics = conn.execute(
            """
            SELECT endpoint, retrieval_mode, reranked, retrieval_ms, context_ms, generation_ms, total_ms, status, created_at
            FROM request_metrics ORDER BY id DESC LIMIT 10
            """
        ).fetchall()

    counts_by_status = {str(r["processing_status"]): int(r["cnt"]) for r in status_rows}
    completed = counts_by_status.get("completed", 0)
    failed = counts_by_status.get("failed", 0) + counts_by_status.get("cleanup_failed", 0)
    processing = sum(
        counts_by_status.get(s, 0)
        for s in ("processing", "extracting", "chunking", "embedding", "storing", "deleting")
    )

    def _r(val: Any) -> float | None:
        return round(float(val), 2) if val is not None else None

    return {
        "documents": {
            "total": int(totals_row["total_documents"] or 0),
            "completed": completed,
            "processing": processing,
            "failed": failed,
            "extracted": counts_by_status.get("extracted", 0) + counts_by_status.get("extracted_with_warnings", 0),
            "total_pages": int(totals_row["total_pages"] or 0),
            "total_chunks": int(totals_row["total_chunks"] or 0),
            "total_embeddings": int(totals_row["total_embeddings"] or 0),
        },
        "conversations": {
            "total_conversations": int(conv_row["cnt"] or 0),
            "total_messages": int(msg_row["cnt"] or 0),
        },
        "chat_latency": {
            "measured_requests": int(avg_row["total_requests"] or 0),
            "avg_retrieval_ms": _r(avg_row["avg_retrieval_ms"]),
            "avg_context_ms": _r(avg_row["avg_context_ms"]),
            "avg_generation_ms": _r(avg_row["avg_generation_ms"]),
            "avg_total_ms": _r(avg_row["avg_total_ms"]),
        },
        "recent_documents": [dict(r) for r in recent_docs],
        "recent_requests": [dict(r) for r in recent_metrics],
    }
