"""
Purpose: Centralized configuration for PageSage AI.

Loads optional values from a local `.env` file and exposes typed, validated
settings (paths, upload limits, OCR defaults, and feature flags) so no magic
numbers are hardcoded across modules.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Standard Windows install locations checked only when PATH & TESSERACT_CMD are unset
_WINDOWS_TESSERACT_DEFAULTS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def resolve_tesseract_cmd(configured_cmd: str = "") -> str | None:
    """
    Resolve the Tesseract executable without requiring manual Windows PATH edits.

    Priority: explicit `TESSERACT_CMD` -> `PATH` (`shutil.which`) -> standard
    Windows `Program Files\\Tesseract-OCR\\tesseract.exe` locations.
    """
    clean = (configured_cmd or "").strip()
    if clean:
        if shutil.which(clean) is not None or Path(clean).is_file():
            return clean
        return None

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    for candidate in _WINDOWS_TESSERACT_DEFAULTS:
        if candidate.is_file():
            return str(candidate)
    return None

# Project root is two levels above this file: app/config.py -> PageSage AI/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load `.env` from the project root if present. Existing OS env vars still win.
load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(name: str, default: bool) -> bool:
    """Parse common boolean strings from environment variables safely."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    """Parse an integer environment variable, falling back if unset/blank."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _get_float(name: str, default: float) -> float:
    """Parse a float environment variable, falling back if unset/blank."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the application."""

    app_name: str
    app_host: str
    app_port: int
    log_level: str

    data_dir: Path
    max_upload_size_mb: int
    max_pages: int
    processing_concurrency: int

    ocr_dpi: int
    ocr_max_dpi: int
    ocr_languages: str
    ocr_confidence_threshold: float
    tesseract_cmd: str

    min_image_dimension_px: int
    enable_image_ocr: bool
    enable_pymupdf4llm_eval: bool

    # Phase 3: Persistent ChromaDB, Qwen3 embeddings, and chunking settings
    chroma_dir: Path
    chroma_collection: str
    embedding_model: str
    embedding_version: str
    embedding_device: str
    embedding_batch_size: int
    embedding_max_length: int
    embedding_normalize: bool
    embedding_dim: int
    chunk_target_tokens: int
    chunk_overlap_tokens: int
    chunk_min_tokens: int
    chunk_max_tokens: int

    # Phase 4: Hybrid retrieval (Dense + BM25 + RRF)
    dense_candidate_k: int
    bm25_candidate_k: int
    retrieval_top_k: int
    rrf_k: int
    retrieval_max_query_chars: int
    bm25_fetch_batch_size: int
    enable_dense_retrieval: bool
    enable_bm25_retrieval: bool
    enable_hybrid_retrieval: bool

    # Phase 5: Local Ollama + Qwen3-1.7B grounded answer generation
    ollama_base_url: str
    generation_model: str
    generation_temperature: float
    max_output_tokens: int
    context_window: int
    generation_timeout: float
    generation_think: bool
    generation_concurrency: int
    ollama_keep_alive: str

    # Phase 6: Optional reranking (disabled by default)
    reranker_enabled: bool
    reranker_model: str
    reranker_candidate_k: int
    reranker_batch_size: int
    reranker_max_length: int
    reranker_timeout: float

    # Optional Cloud Provider: Groq API (disabled until GROQ_API_KEY is set in .env)
    groq_api_key: str
    groq_base_url: str
    groq_model: str
    groq_timeout: float

    @property
    def max_upload_size_bytes(self) -> int:
        """Upload limit converted to bytes for streaming checks."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        """Directory storing validated original PDFs renamed by document_id."""
        return self.data_dir / "uploads"

    @property
    def processed_dir(self) -> Path:
        """Directory storing standardized processed JSON files."""
        return self.data_dir / "processed"

    @property
    def images_dir(self) -> Path:
        """Directory storing extracted images/figures grouped by document_id."""
        return self.data_dir / "images"

    @property
    def temp_dir(self) -> Path:
        """Temporary staging directory cleaned up after every upload attempt."""
        return self.data_dir / "temp"

    @property
    def db_path(self) -> Path:
        """SQLite metadata database file path."""
        return self.data_dir / "pagesage.db"

    @property
    def frontend_dir(self) -> Path:
        """Frontend source directory (renamed from static/ to frontend/ in Phase 7)."""
        return PROJECT_ROOT / "frontend"

    @property
    def frontend_dist_dir(self) -> Path:
        """Built React + Vite production bundle directory served by FastAPI."""
        return self.frontend_dir / "dist"

    @property
    def static_dir(self) -> Path:
        """Backwards-compatible alias resolving to built frontend/dist or frontend/."""
        dist = self.frontend_dist_dir
        if (dist / "index.html").is_file():
            return dist
        return self.frontend_dir


def load_settings() -> Settings:
    """Build a Settings object from environment variables and safe defaults."""
    raw_data_dir = os.getenv("DATA_DIR", "data").strip() or "data"
    data_dir = Path(raw_data_dir)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()

    max_upload_size_mb = max(1, _get_int("MAX_UPLOAD_SIZE_MB", 25))
    max_pages = max(1, _get_int("MAX_PAGES", 300))
    processing_concurrency = max(1, _get_int("PROCESSING_CONCURRENCY", 1))

    ocr_max_dpi = max(100, _get_int("OCR_MAX_DPI", 300))
    ocr_dpi = min(max(100, _get_int("OCR_DPI", 200)), ocr_max_dpi)

    # Resolve ChromaDB directory (relative to project root unless absolute)
    raw_chroma_dir = os.getenv("CHROMA_DIR", "").strip()
    if raw_chroma_dir:
        chroma_dir = Path(raw_chroma_dir)
        if not chroma_dir.is_absolute():
            chroma_dir = (PROJECT_ROOT / chroma_dir).resolve()
    else:
        chroma_dir = data_dir / "chroma_db"

    chunk_target_tokens = max(64, _get_int("CHUNK_TARGET_TOKENS", 500))
    chunk_max_tokens = max(chunk_target_tokens, _get_int("CHUNK_MAX_TOKENS", 650))
    chunk_min_tokens = min(max(1, _get_int("CHUNK_MIN_TOKENS", 40)), chunk_target_tokens)
    chunk_overlap_tokens = min(
        max(0, _get_int("CHUNK_OVERLAP_TOKENS", 75)),
        max(0, chunk_target_tokens - 1),
    )

    return Settings(
        app_name=os.getenv("APP_NAME", "PageSage AI").strip() or "PageSage AI",
        app_host=os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        app_port=_get_int("APP_PORT", 8000),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        data_dir=data_dir,
        max_upload_size_mb=max_upload_size_mb,
        max_pages=max_pages,
        processing_concurrency=processing_concurrency,
        ocr_dpi=ocr_dpi,
        ocr_max_dpi=ocr_max_dpi,
        ocr_languages=os.getenv("OCR_LANGUAGES", "eng").strip() or "eng",
        ocr_confidence_threshold=_get_float("OCR_CONFIDENCE_THRESHOLD", 65.0),
        tesseract_cmd=os.getenv("TESSERACT_CMD", "").strip(),
        min_image_dimension_px=max(16, _get_int("MIN_IMAGE_DIMENSION_PX", 80)),
        enable_image_ocr=_get_bool("ENABLE_IMAGE_OCR", True),
        enable_pymupdf4llm_eval=_get_bool("ENABLE_PYMUPDF4LLM_EVAL", True),
        chroma_dir=chroma_dir,
        chroma_collection=os.getenv("CHROMA_COLLECTION", "pagesage_documents").strip() or "pagesage_documents",
        embedding_model=os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B").strip()
        or "Qwen/Qwen3-Embedding-0.6B",
        embedding_version=os.getenv("EMBEDDING_VERSION", "qwen3-emb-0.6b-v1").strip() or "qwen3-emb-0.6b-v1",
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu").strip().lower() or "cpu",
        embedding_batch_size=max(1, _get_int("EMBEDDING_BATCH_SIZE", 4)),
        embedding_max_length=max(128, _get_int("EMBEDDING_MAX_LENGTH", 1024)),
        embedding_normalize=_get_bool("EMBEDDING_NORMALIZE", True),
        embedding_dim=max(64, _get_int("EMBEDDING_DIM", 1024)),
        chunk_target_tokens=chunk_target_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        chunk_min_tokens=chunk_min_tokens,
        chunk_max_tokens=chunk_max_tokens,
        dense_candidate_k=max(1, min(_get_int("DENSE_CANDIDATE_K", 20), 100)),
        bm25_candidate_k=max(1, min(_get_int("BM25_CANDIDATE_K", 20), 100)),
        retrieval_top_k=max(1, min(_get_int("RETRIEVAL_TOP_K", 8), 50)),
        rrf_k=max(1, _get_int("RRF_K", 60)),
        retrieval_max_query_chars=max(50, _get_int("RETRIEVAL_MAX_QUERY_CHARS", 1000)),
        bm25_fetch_batch_size=max(10, _get_int("BM25_FETCH_BATCH_SIZE", 200)),
        enable_dense_retrieval=_get_bool("ENABLE_DENSE_RETRIEVAL", True),
        enable_bm25_retrieval=_get_bool("ENABLE_BM25_RETRIEVAL", True),
        enable_hybrid_retrieval=_get_bool("ENABLE_HYBRID_RETRIEVAL", True),
        ollama_base_url=(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434").rstrip("/"),
        generation_model=os.getenv("GENERATION_MODEL", "qwen3:1.7b").strip() or "qwen3:1.7b",
        generation_temperature=min(max(0.0, _get_float("GENERATION_TEMPERATURE", 0.2)), 2.0),
        max_output_tokens=max(64, _get_int("MAX_OUTPUT_TOKENS", 1024)),
        context_window=max(512, _get_int("CONTEXT_WINDOW", 4096)),
        generation_timeout=max(5.0, _get_float("GENERATION_TIMEOUT", 120.0)),
        generation_think=_get_bool("GENERATION_THINK", False),
        generation_concurrency=max(1, _get_int("GENERATION_CONCURRENCY", 1)),
        ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "5m").strip() or "5m",
        reranker_enabled=_get_bool("RERANKER_ENABLED", False),
        reranker_model=os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B").strip()
        or "Qwen/Qwen3-Reranker-0.6B",
        reranker_candidate_k=max(1, min(_get_int("RERANKER_CANDIDATE_K", 10), 50)),
        reranker_batch_size=max(1, min(_get_int("RERANKER_BATCH_SIZE", 2), 16)),
        reranker_max_length=max(128, min(_get_int("RERANKER_MAX_LENGTH", 1024), 4096)),
        reranker_timeout=max(1.0, _get_float("RERANKER_TIMEOUT", 120.0)),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_base_url=(
            os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
            or "https://api.groq.com/openai/v1"
        ).rstrip("/"),
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b",
        groq_timeout=max(5.0, _get_float("GROQ_TIMEOUT", 60.0)),
    )


def ensure_directories(cfg: Settings) -> None:
    """Create all required runtime directories if they do not already exist."""
    for folder in (
        cfg.data_dir,
        cfg.uploads_dir,
        cfg.processed_dir,
        cfg.images_dir,
        cfg.temp_dir,
        cfg.chroma_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)


# Module-level singleton used across the FastAPI app.
settings = load_settings()
