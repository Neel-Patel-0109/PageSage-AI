"""
Purpose: Phase 3 FastAPI routes for vector storage stats, embedding status,
explicit embedding trigger/retry, and safe multi-store document deletion.

Routes keep thin validation/HTTP handling here and delegate all processing to
`DocumentService` and `EmbeddingPipeline`.
"""

from __future__ import annotations

import logging
import re
import threading

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import (
    DeleteDocumentResponse,
    DocumentEmbeddingStatus,
    StorageStatsResponse,
)
from app.services.chunker import chunk_document
from app.services.document_service import DocumentService
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger("pagesage.api.storage")

router = APIRouter(prefix="/api", tags=["storage"])

# Restrict document IDs to safe characters to block path-traversal strings
_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")

# Shared serialization lock so auto-indexing and manual Index buttons never run
# two CPU embedding jobs at the same time on a 16 GB RAM laptop.
EMBEDDING_JOB_LOCK = threading.Lock()

# Lazy module-level singletons (never load the 0.6B model on startup!)
_vector_store: VectorStore | None = None
_embedding_service: EmbeddingService | None = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(
            settings.chroma_dir,
            collection_name=settings.chroma_collection,
            embedding_model=settings.embedding_model,
            embedding_version=settings.embedding_version,
            embedding_dim=settings.embedding_dim,
            normalized=settings.embedding_normalize,
        )
    return _vector_store


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(
            model_name=settings.embedding_model,
            model_version=settings.embedding_version,
            device=settings.embedding_device,
            expected_dim=settings.embedding_dim,
            max_length=settings.embedding_max_length,
            batch_size=settings.embedding_batch_size,
            normalize=settings.embedding_normalize,
        )
    return _embedding_service


def get_document_service() -> DocumentService:
    return DocumentService(db_path=settings.db_path, vector_store=get_vector_store())


def get_embedding_pipeline() -> EmbeddingPipeline:
    return EmbeddingPipeline(
        db_path=settings.db_path,
        vector_store=get_vector_store(),
        embedding_service=get_embedding_service(),
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        min_tokens=settings.chunk_min_tokens,
        max_tokens=settings.chunk_max_tokens,
    )


def _validate_doc_id(document_id: str) -> str:
    clean = (document_id or "").strip()
    if not _SAFE_DOC_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid document_id format.")
    return clean


@router.get("/storage/stats", response_model=StorageStatsResponse)
def storage_stats() -> StorageStatsResponse:
    """Return real document, chunk, and ChromaDB vector counts (no fake metrics)."""
    try:
        return get_document_service().get_storage_stats()
    except Exception as exc:
        logger.exception("Failed reading storage stats: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to read vector storage statistics.",
        ) from exc


@router.get("/documents/{document_id}/embedding-status", response_model=DocumentEmbeddingStatus)
def document_embedding_status(document_id: str) -> DocumentEmbeddingStatus:
    """Return accurate Phase 3 indexing status for one document."""
    clean_id = _validate_doc_id(document_id)
    status = get_document_service().get_embedding_status(clean_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return status


@router.post("/documents/{document_id}/embed", response_model=DocumentEmbeddingStatus)
def trigger_document_embedding(document_id: str) -> DocumentEmbeddingStatus:
    """Trigger or retry Phase 3 chunking + embedding for an extracted document JSON."""
    clean_id = _validate_doc_id(document_id)
    doc_service = get_document_service()
    if doc_service.get_document_row(clean_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    json_path = settings.processed_dir / f"{clean_id}.json"
    if not json_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Extracted document JSON is not available yet. Complete Phase 2 ingestion first.",
        )

    try:
        with EMBEDDING_JOB_LOCK:
            result = get_embedding_pipeline().process_document_from_json(json_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Embedding trigger failed for '%s': %s", clean_id, type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Embedding pipeline failed. Check document status and server logs.",
        ) from exc

    # Refresh BM25 index so newly embedded chunks become immediately searchable
    from app.api.retrieval import safe_refresh_bm25

    safe_refresh_bm25()
    return result


@router.get("/documents/{document_id}/chunks")
def get_document_chunks_and_vectors(
    document_id: str,
    include_vectors: bool = Query(default=True),
    preview_dims: int = Query(default=12, ge=1, le=64),
    full_vector: bool = Query(default=False),
) -> dict:
    """
    Return real chunks and (when embedded) real ChromaDB vectors for UI testing.

    - If stored in ChromaDB: returns stored chunks, metadata, vector dimension,
      L2 norm, first `preview_dims` floats (and optional full vector).
    - If not embedded yet: generates a live preview from `data/processed/<id>.json`
      using `chunk_document()` so chunks can be inspected before running embeddings.
    """
    import json
    import math

    clean_id = _validate_doc_id(document_id)
    doc_service = get_document_service()
    doc_row = doc_service.get_document_row(clean_id)
    if doc_row is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Prefer real stored ChromaDB records if embeddings already exist
    store = get_vector_store()
    chroma_count = 0
    try:
        chroma_count = store.count_by_document(clean_id)
    except Exception:
        chroma_count = 0

    if chroma_count > 0:
        data = store.get_by_document(clean_id, include_embeddings=include_vectors)
        ids = list(data.get("ids") or [])
        docs = list(data.get("documents") or [])
        metas = list(data.get("metadatas") or [])
        raw_embeddings = data.get("embeddings") if include_vectors else None
        embeddings = list(raw_embeddings) if raw_embeddings is not None else []

        items = []
        for idx, chunk_id in enumerate(ids):
            meta = dict(metas[idx]) if idx < len(metas) and metas[idx] else {}
            vec_raw = embeddings[idx] if include_vectors and idx < len(embeddings) else None
            vec_list = None
            vec_dim = None
            vec_norm = None
            vec_preview = None
            if vec_raw is not None:
                vec_list = vec_raw.tolist() if hasattr(vec_raw, "tolist") else list(vec_raw)
                vec_dim = len(vec_list)
                vec_norm = round(math.sqrt(sum(float(v) * float(v) for v in vec_list)), 6)
                vec_preview = [round(float(v), 6) for v in vec_list[:preview_dims]]

            items.append(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": int(meta.get("chunk_index", idx + 1)),
                    "page_number": int(meta.get("page_number", 0)),
                    "page_range": str(meta.get("page_range", "")),
                    "section_heading": str(meta.get("section_heading", "")),
                    "content_type": str(meta.get("content_type", "text")),
                    "extraction_method": str(meta.get("extraction_method", "unknown")),
                    "text": docs[idx] if idx < len(docs) else "",
                    "token_count": None,
                    "stored_in_chroma": True,
                    "embedding_model": meta.get("embedding_model"),
                    "embedding_version": meta.get("embedding_version"),
                    "vector_dim": vec_dim,
                    "vector_norm": vec_norm,
                    "vector_preview": vec_preview,
                    "full_vector": [round(float(v), 6) for v in vec_list] if (full_vector and vec_list is not None) else None,
                }
            )
        items.sort(key=lambda item: item["chunk_index"])
        return {
            "document_id": clean_id,
            "filename": doc_row["original_filename"],
            "source": "chromadb",
            "total_chunks": len(items),
            "stored_in_chroma": True,
            "embedding_model": doc_row.get("embedding_model"),
            "chunks": items,
        }

    # Not embedded yet -> live chunk preview directly from extracted Phase 2 JSON
    json_path = settings.processed_dir / f"{clean_id}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Extracted document JSON not found.")
    with json_path.open("r", encoding="utf-8") as handle:
        doc_json = json.load(handle)

    preview_chunks = chunk_document(
        doc_json,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        min_tokens=settings.chunk_min_tokens,
        max_tokens=settings.chunk_max_tokens,
    )
    items = [
        {
            "chunk_id": c.chunk_id,
            "chunk_index": c.chunk_index,
            "page_number": c.page_number,
            "page_range": c.page_range,
            "section_heading": c.section_heading,
            "content_type": c.content_type,
            "extraction_method": c.extraction_method,
            "text": c.text,
            "token_count": c.token_count,
            "stored_in_chroma": False,
            "embedding_model": None,
            "embedding_version": None,
            "vector_dim": None,
            "vector_norm": None,
            "vector_preview": None,
            "full_vector": None,
        }
        for c in preview_chunks
    ]
    return {
        "document_id": clean_id,
        "filename": doc_row["original_filename"],
        "source": "preview_not_embedded",
        "total_chunks": len(items),
        "stored_in_chroma": False,
        "embedding_model": None,
        "chunks": items,
    }


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(document_id: str) -> JSONResponse | DeleteDocumentResponse:
    """Safely delete one document across ChromaDB, local files, and SQLite."""
    clean_id = _validate_doc_id(document_id)
    try:
        result = get_document_service().delete_document_safely(
            clean_id,
            uploads_dir=settings.uploads_dir,
            processed_dir=settings.processed_dir,
            images_dir=settings.images_dir,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found.") from exc

    if result.status == "cleanup_failed":
        return JSONResponse(status_code=500, content=result.model_dump())

    # Remove deleted document from in-memory BM25 index immediately
    from app.api.retrieval import safe_refresh_bm25

    safe_refresh_bm25()
    return result
