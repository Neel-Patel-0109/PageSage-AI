"""
Purpose: Pydantic request/response schemas for PageSage AI.

Pydantic validates API inputs and guarantees that every endpoint returns
predictable JSON shapes. In Step 1 this covers health and error responses;
document/page/table/image schemas will be added in Steps 3-8.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ComponentStatus(BaseModel):
    """Health report for a single backend dependency."""

    available: bool
    version: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response body returned by `GET /api/health`."""

    app_name: str
    status: str
    phase: str
    database: ComponentStatus
    pymupdf: ComponentStatus
    pymupdf4llm: ComponentStatus
    pillow: ComponentStatus
    tesseract: ComponentStatus
    process_memory_mb: Optional[float] = None
    limits: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Consistent safe error payload returned to clients (no stack traces)."""

    error: str
    detail: str


# ---------------------------------------------------------------------------
# Phase 3: Chunking, Embeddings & Persistent Vector Storage Schemas
# ---------------------------------------------------------------------------


class ChunkRecord(BaseModel):
    """
    Standardized chunk produced by `app/services/chunker.py`.

    Carries enough metadata to survive embedding, ChromaDB storage, SQLite
    sync, and Phase 4 hybrid retrieval with exact document/page citations.
    """

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_number: int
    page_range: str
    text: str
    token_count: int
    section_heading: str = ""
    content_type: str = "text"  # "text" | "table" | "ocr"
    extraction_method: str = "unknown"
    subject: str = ""

    def to_chroma_metadata(
        self,
        *,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        normalized: bool,
    ) -> dict[str, str | int | float | bool]:
        """
        Convert chunk metadata into ChromaDB-safe scalar types only.

        ChromaDB accepts `str`, `int`, `float`, `bool` (never `None` or nested dicts).
        """
        return {
            "document_id": str(self.document_id),
            "filename": str(self.filename),
            "page_number": int(self.page_number),
            "page_range": str(self.page_range),
            "chunk_id": str(self.chunk_id),
            "chunk_index": int(self.chunk_index),
            "section_heading": str(self.section_heading or ""),
            "content_type": str(self.content_type or "text"),
            "extraction_method": str(self.extraction_method or "unknown"),
            "subject": str(self.subject or ""),
            "embedding_model": str(embedding_model),
            "embedding_version": str(embedding_version),
            "embedding_dim": int(embedding_dim),
            "normalized": bool(normalized),
        }


class DocumentEmbeddingStatus(BaseModel):
    """Accurate Phase 3 indexing status for one document."""

    document_id: str
    filename: str
    processing_status: str
    total_pages: int = 0
    chunk_count: int = 0
    stored_embedding_count: int = 0
    embedding_model: Optional[str] = None
    embedding_version: Optional[str] = None
    embedding_duration_ms: Optional[int] = None
    error_message: Optional[str] = None


class StorageStatsResponse(BaseModel):
    """Real storage and vector collection statistics (no hardcoded values)."""

    collection_name: str
    total_documents: int
    completed_documents: int
    failed_documents: int
    total_sql_chunks: int
    total_chroma_embeddings: int
    embedding_model: str
    embedding_version: str
    embedding_dim: int
    is_consistent: bool


class DeleteDocumentResponse(BaseModel):
    """Transparent result of deleting a document across ChromaDB, files, and SQLite."""

    document_id: str
    status: str  # "deleted" | "cleanup_failed"
    chroma_deleted_count: int = 0
    files_deleted: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 4: Hybrid Retrieval (Dense + BM25 + Reciprocal Rank Fusion) Schemas
# ---------------------------------------------------------------------------


class RetrievalRequest(BaseModel):
    """Validated request body for `POST /api/retrieval/search`."""

    query: str = Field(..., min_length=1, max_length=1000)
    document_ids: Optional[list[str]] = None
    subject: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    dense_candidate_k: Optional[int] = Field(default=None, ge=1, le=100)
    bm25_candidate_k: Optional[int] = Field(default=None, ge=1, le=100)


class RetrievedChunk(BaseModel):
    """Single ranked chunk returned by Dense, BM25, or Hybrid (RRF) retrieval."""

    final_rank: int
    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_number: int
    page_range: str = ""
    chunk_index: int = 0
    section_heading: str = ""
    content_type: str = "text"
    extraction_method: str = "unknown"
    subject: str = ""
    embedding_model: Optional[str] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_distance: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rrf_rank: Optional[int] = None
    reranker_score: Optional[float] = None
    reranker_rank: Optional[int] = None


class RetrievalCounts(BaseModel):
    """Actual candidate counts produced at each retrieval stage."""

    eligible_documents: int = 0
    dense: int = 0
    bm25: int = 0
    fused: int = 0
    reranked: int = 0


class RetrievalTimings(BaseModel):
    """Actual measured wall-clock durations in milliseconds (never hardcoded)."""

    query_embedding: Optional[float] = None
    dense_search: Optional[float] = None
    bm25_search: Optional[float] = None
    fusion: Optional[float] = None
    reranking: Optional[float] = None
    total: float = 0.0


class RetrievalResponse(BaseModel):
    """Response body for `POST /api/retrieval/search` (chunks only, no LLM answer)."""

    success: bool
    retrieval_mode: str  # "hybrid" | "dense_only" | "bm25_only" | "none"
    degraded: bool = False
    reranked: bool = False
    reranker_model: Optional[str] = None
    query: str
    filters: dict[str, Any] = Field(default_factory=dict)
    results: list[RetrievedChunk] = Field(default_factory=list)
    result_counts: RetrievalCounts = Field(default_factory=RetrievalCounts)
    timings_ms: RetrievalTimings = Field(default_factory=RetrievalTimings)
    warnings: list[str] = Field(default_factory=list)


class RetrievalHealthResponse(BaseModel):
    """Verified health report for Dense, BM25, and Hybrid retrieval components."""

    dense_available: bool
    embedding_model_loaded: bool
    embedding_model_name: str
    chroma_available: bool
    chroma_collection: str
    chroma_chunk_count: int = 0
    bm25_ready: bool
    bm25_chunk_count: int = 0
    bm25_last_refreshed_at: Optional[str] = None
    is_consistent: bool = False
    reranker_enabled: bool = False
    reranker_loaded: bool = False
    reranker_model_name: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 5: Grounded Answer Generation & PDF Citations (Ollama + Qwen3-1.7B)
# ---------------------------------------------------------------------------


class ChatAskRequest(BaseModel):
    """Validated request body for `POST /api/chat/ask`."""

    query: str = Field(..., min_length=1, max_length=1000)
    document_ids: Optional[list[str]] = None
    subject: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    search_mode: str = Field(default="hybrid")  # "hybrid" (reuses Phase 4 pipeline)
    conversation_id: Optional[str] = None
    provider: str = Field(default="ollama")  # "ollama" (local default) | "groq" (optional cloud)
    model: Optional[str] = None


class CitationItem(BaseModel):
    """Backend-validated citation resolved strictly from actual retrieved metadata."""

    source_label: str
    document_id: str
    filename: str
    page_number: int
    page_range: str = ""
    chunk_id: str
    section_heading: str = ""


class RetrievalSummary(BaseModel):
    """Compact summary of Phase 4 retrieval & context-building for a chat answer."""

    mode: str
    degraded: bool = False
    results_count: int = 0
    evidence_used: int = 0
    evidence_dropped: int = 0
    evidence_duplicates_skipped: int = 0


class OllamaMetrics(BaseModel):
    """
    Native metrics reported by Ollama `/api/chat` (units converted from ns to ms).

    Note: `total_duration_ms` measures Ollama's own work, NOT the full HTTP
    round-trip or Phase 4 retrieval time experienced by the user.
    """

    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    load_duration_ms: Optional[float] = None
    prompt_eval_duration_ms: Optional[float] = None
    eval_duration_ms: Optional[float] = None
    total_duration_ms: Optional[float] = None
    tokens_per_sec: Optional[float] = None


class GenerationSummary(BaseModel):
    """Metadata describing the LLM generation run (Local Ollama or optional Groq)."""

    provider: str = "ollama"
    model: str
    think_enabled: bool = False
    ollama_metrics: Optional[OllamaMetrics] = None


class ChatTimings(BaseModel):
    """Real end-to-end measured wall-clock latencies in milliseconds."""

    retrieval_ms: float = 0.0
    context_building_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class ChatAnswerResponse(BaseModel):
    """Structured answer response returned by `POST /api/chat/ask`."""

    answer: str
    status: str  # "success" | "insufficient_evidence"
    insufficient_evidence: bool
    citations: list[CitationItem] = Field(default_factory=list)
    invalid_citation_labels: list[str] = Field(default_factory=list)
    retrieval: RetrievalSummary = Field(default_factory=lambda: RetrievalSummary(mode="none"))
    generation: GenerationSummary
    timings: ChatTimings = Field(default_factory=ChatTimings)
    warnings: list[str] = Field(default_factory=list)
    conversation_id: Optional[str] = None
    message_id: Optional[int] = None


class ChatProviderOption(BaseModel):
    """Selectable LLM option surfaced in the Chat UI dropdown (zero secrets)."""

    id: str
    provider: str  # "ollama" | "groq"
    model: str
    label: str
    is_cloud: bool = False
    available: bool = False
    note: str = ""


class ChatHealthResponse(BaseModel):
    """Live connectivity and model readiness check for Local Ollama and optional Groq."""

    ollama_available: bool
    model_name: str
    model_installed: bool
    installed_models: list[str] = Field(default_factory=list)
    think_enabled: bool = False
    context_window: int = 4096
    default_provider: str = "ollama"
    groq_configured: bool = False
    groq_model: str = "qwen/qwen3.8-27b"
    providers: list[ChatProviderOption] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 7: Persistent Conversations & Validated Runtime Settings
# ---------------------------------------------------------------------------


class ConversationCreateRequest(BaseModel):
    """Request body for creating a new isolated chat conversation."""

    title: str = Field(default="New Conversation", max_length=120)
    document_ids: Optional[list[str]] = None


class RuntimeSettingsUpdate(BaseModel):
    """Strictly bounded mutable retrieval & generation settings."""

    dense_candidate_k: Optional[int] = Field(default=None, ge=1, le=100)
    bm25_candidate_k: Optional[int] = Field(default=None, ge=1, le=100)
    retrieval_top_k: Optional[int] = Field(default=None, ge=1, le=50)
    rrf_k: Optional[int] = Field(default=None, ge=1, le=200)
    context_window: Optional[int] = Field(default=None, ge=512, le=16384)
    generation_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: Optional[int] = Field(default=None, ge=64, le=4096)
    reranker_enabled: Optional[bool] = None
    reranker_candidate_k: Optional[int] = Field(default=None, ge=1, le=50)
