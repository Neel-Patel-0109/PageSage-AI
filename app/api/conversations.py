"""
Purpose: FastAPI routes for Phase 7 persistent conversation history,
validated mutable runtime settings, and real request monitoring metrics.
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas import ConversationCreateRequest, RuntimeSettingsUpdate
from app.services.conversation_service import (
    create_conversation,
    delete_conversation,
    get_conversation_with_messages,
    get_effective_settings,
    get_monitoring_summary,
    list_conversations,
    update_app_settings,
)

router = APIRouter(prefix="/api", tags=["phase7"])

_SAFE_CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")


def _validate_conv_id(conversation_id: str) -> str:
    clean = (conversation_id or "").strip()
    if not _SAFE_CONV_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid conversation_id format.")
    return clean


@router.get("/conversations")
def api_list_conversations() -> dict[str, Any]:
    """Return all saved conversations ordered newest-updated first."""
    items = list_conversations(settings.db_path)
    return {"conversations": items, "total": len(items)}


@router.post("/conversations", status_code=201)
def api_create_conversation(request: ConversationCreateRequest) -> dict[str, Any]:
    """Create a new isolated conversation thread."""
    return create_conversation(
        settings.db_path,
        title=request.title,
        document_ids=request.document_ids,
    )


@router.get("/conversations/{conversation_id}")
def api_get_conversation(conversation_id: str) -> dict[str, Any]:
    """Fetch one conversation and all ordered messages."""
    clean_id = _validate_conv_id(conversation_id)
    conv = get_conversation_with_messages(settings.db_path, clean_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@router.delete("/conversations/{conversation_id}")
def api_delete_conversation(conversation_id: str) -> dict[str, Any]:
    """Delete one conversation and its messages cleanly."""
    clean_id = _validate_conv_id(conversation_id)
    deleted = delete_conversation(settings.db_path, clean_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": clean_id}


@router.get("/settings")
def api_get_settings() -> dict[str, Any]:
    """Return effective validated runtime retrieval/generation settings (no secrets)."""
    effective = get_effective_settings(settings.db_path, settings)
    return {
        "settings": effective,
        "models": {
            "embedding_model": settings.embedding_model,
            "generation_model": settings.generation_model,
            "reranker_model": settings.reranker_model,
            "ollama_base_url": settings.ollama_base_url,
            "chroma_collection": settings.chroma_collection,
        },
        "limits": {
            "max_upload_size_mb": settings.max_upload_size_mb,
            "max_pages": settings.max_pages,
            "processing_concurrency": settings.processing_concurrency,
        },
    }


@router.put("/settings")
def api_update_settings(payload: RuntimeSettingsUpdate) -> dict[str, Any]:
    """Persist validated runtime settings in SQLite so retrieval/chat immediately use them."""
    updates = payload.model_dump(exclude_none=True)
    effective = update_app_settings(settings.db_path, settings, updates)
    return {"updated": True, "settings": effective}


@router.get("/monitoring")
def api_get_monitoring() -> dict[str, Any]:
    """Return real document/conversation counts and measured request latency averages."""
    return get_monitoring_summary(settings.db_path)
