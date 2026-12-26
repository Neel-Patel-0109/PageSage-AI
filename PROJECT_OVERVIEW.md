# PROJECT_OVERVIEW.md — PageSage AI (Your Local PDF Knowledge Assistant)

> **Purpose of this document:** A single, accurate, beginner-friendly master guide to the entire **PageSage AI** codebase. It is updated after every meaningful implementation step and strictly separates what is **Implemented & Tested** from what is **Pending / Planned**.
>
> **Last Updated:** 2026-12-26 (After **Phase 5 COMPLETE — Ollama + Qwen3-1.7B Grounded Generation, Citation Validation & Live AI Chat**)

---

## 1. Quick Status Board

| Area | Status | Notes |
| --- | --- | --- |
| Project bootstrap (`.gitignore`, `.env.example`, `requirements.txt`, `README.md`) | **Implemented & Tested** | Python 3.13 `.venv` created and all Step 1 dependencies installed |
| Configuration loader (`app/config.py`) | **Implemented & Tested** | Loads `.env` safely with CPU-friendly defaults |
| SQLite metadata database (`app/database.py`) | **Implemented & Tested** | Creates 4 tables (`documents`, `pages`, `images`, `warnings`) + startup crash recovery |
| Health API (`GET /api/health` in `app/api/health.py`) | **Implemented & Tested** | Reports live status of DB, PyMuPDF, PyMuPDF4LLM, Pillow, Tesseract, RAM, limits |
| FastAPI entry point (`app/main.py`) | **Implemented & Tested** | Lifespan init, safe global error handler, static serving |
| Minimal frontend health viewer (`static/index.html`) | **Superseded by Step F1** | Replaced with full modular bright SaaS UI shell |
| Frontend Step F1 (6 CSS files, `logo.svg`, `ui.js`, `api.js`, `app.js`, `index.html`) | **Implemented & Tested (Routes/MIME)** | All 10 static assets verified via `pytest` (`4 passed in 1.70s`); visual browser check pending |
| Frontend Step F2 (`dashboard.js`, `settings.js`) | **Pending / Planned** | Next frontend step |
| Frontend Step F3 (`upload.js`, `documents.js`, `inspection.js`) | **Pending / Planned** | Connects to backend Step 9 |
| Frontend Step F4 (`rag-playground.js`, `chat.js`) | **Pending / Planned** | Connects to backend Phases 3–6 |
| Step 1 pytest suite (`tests/test_health.py`) | **Implemented & Tested** | `4 passed in 1.70s` (includes static asset MIME checks) |
| File validation & safe storage (Phase 2, Step 2) | **Pending / Planned** | Not created yet |
| PDF extraction, tables, OCR, images, cleaning (Phase 2, Steps 3–8) | **Pending / Planned** | Not created yet |
| Upload/list/detail/page-preview/delete APIs (Phase 2, Step 9) | **Pending / Planned** | Not created yet |
| Full upload & document manager UI (Phase 2, Step 10) | **Pending / Planned** | Not created yet |
| Chunking (`app/services/chunker.py`), Phase 3 config, additive SQLite `chunks` migration & schemas | **Implemented & Tested** | `12 passed in 1.52s` (8 new tests in `tests/test_chunker.py` + 4 in `test_health.py`); real `data/pagesage.db` migrated safely |
| `chromadb`, CPU `torch`, `sentence-transformers`, `transformers>=4.51.0` | **Implemented & Tested** | Installed prebuilt Python 3.13 Windows wheels (`torch==2.16.0+cpu`, `chromadb==1.5.9`, `transformers==5.27.1`, `sentence-transformers==6.3.0`) |
| Persistent ChromaDB wrapper (`app/services/vector_store.py`) + mandatory 5-step multi-PDF test | **Implemented & Tested** | `16 passed in 14.95s` (4 real persistent ChromaDB tests in `tests/test_vector_store.py`) |
| Embedding service (`app/services/embedding_service.py`) + unit tests | **Implemented & Tested (Mocked)** | `20 passed in 6.65s` (4 unit tests in `tests/test_embeddings.py`); real ~1.2 GB `Qwen/Qwen3-Embedding-0.6B` weights not downloaded yet |
| `embedding_pipeline.py`, `document_service.py`, `app/api/storage.py` | **Implemented & Tested** | `25 passed in 12.69s` (5 tests in `tests/test_embedding_pipeline.py` covering multi-PDF retention, restart, safe delete, replacement, `failed`/`cleanup_failed`, and API routes) |
| Real `Qwen/Qwen3-Embedding-0.6B` (~1.2 GB) download & CPU benchmark | **Pending / Not Yet Run** | Weights not downloaded yet; `EmbeddingService` tested via deterministic fake injection |
| Phase 2 PDF upload, validation, extraction, tables, OCR fallback & `documents.py` | **Implemented & Tested** | `POST /api/upload`, `GET /api/documents`, `GET /api/documents/{id}`, `GET /api/documents/{id}/pages/{n}` (OCR warns honestly if Tesseract not installed) |
| Chunk & vector preview endpoint (`GET /api/documents/{id}/chunks`) | **Implemented & Tested** | Shows live chunk preview before embedding & real ChromaDB vectors (dim, L2 norm, preview floats) after embedding |
| Live Frontend Views (`views.css`, `dashboard.js`, `settings.js`, `upload.js`, `documents.js`, `inspection.js`) | **Implemented & Tested (Routes/MIME)** | All 16 static assets pass HTTP `200` & MIME checks (`26 passed in 14.31s`); visual browser check ready for user! |
| BM25, semantic search, RRF hybrid retrieval & live RAG Playground (Phase 4) | **Implemented & Tested** | `41 passed in 15.77s`; `eval_retrieval.py` verified (mock mode). Real Qwen3-Embedding-0.6B `--real-model` benchmark & live UI search on completed PDFs ready for user run |
| Local Ollama + `Qwen3-1.7B` answer generation, citation validation & live AI Chat (Phase 5) | **Implemented & Tested (Mocked)** | `54 passed in 14.83s`; `scripts/eval_answers.py` ready. Run `ollama pull qwen3:1.7b` for real live generation (only `qwen2.5:3b` was found installed locally) |
| Optional `Qwen3-Reranker-0.6B` & evaluation (Phase 6) | **Pending / Planned** | Not created yet |
| Complete RAG chat frontend & polish (Phase 7) | **Pending / Planned** | Not created yet |

---

## 2. What PageSage AI Is (Beginner-Friendly)

**PageSage AI** is a private, local web application that lets you upload PDF documents and ask questions about them using **Retrieval-Augmented Generation (RAG)**.

In plain language, **RAG** works like an open-book exam instead of a closed-book memory test:
1. **Reading & Indexing (Ingestion):** Your laptop reads each PDF page by page (using OCR when a page is scanned), cleans and structures the text/tables/images, breaks long text into smaller overlapping pieces called *chunks*, converts each chunk into meaning-capturing numbers called *vectors* (embeddings), and stores everything locally.
2. **Searching (Retrieval):** When you ask a question, the app searches both by **meaning** (semantic vector search via ChromaDB) and by **exact words** (keyword search via BM25), then blends the two rankings with **Reciprocal Rank Fusion (RRF)** (and optionally sharpens the top picks with a **reranker**).
3. **Answering (Generation):** The app hands only the best matching excerpts — tagged with their exact document name and page number — to a small local AI model (**Qwen3-1.7B** running inside **Ollama**). The model writes an answer grounded strictly in those excerpts and tells you honestly if the answer is not in your documents.

Because everything runs locally on a **Windows laptop with ~16 GB RAM and no dedicated GPU**, the app is designed to be lightweight, CPU-first, and modular.

---

## 3. Actual Current Folder Structure

Only files that **actually exist right now** are listed below:

```text
PageSage AI/
├── app/
│   ├── __init__.py          # Marks `app` as a Python package
│   ├── main.py              # FastAPI app entry point, startup/shutdown, error handler, static files
│   ├── config.py            # Centralized Settings (Phase 2 + Phase 3 chunking/embedding/Chroma vars)
│   ├── database.py          # SQLite schema (5 tables), additive migrations, crash/delete recovery
│   ├── schemas.py           # Pydantic models (health, error, ChunkRecord, storage/delete schemas)
│   ├── api/
│   │   ├── __init__.py          # Marks `app.api` as a Python package
│   │   ├── health.py            # GET /api/health endpoint
│   │   └── storage.py           # GET /api/storage/stats, embedding status/trigger, safe DELETE
│   └── services/
│       ├── __init__.py          # Marks `app.services` as a Python package
│       ├── chunker.py           # Structure-aware chunker (headings, paragraphs, tables, overlap, Unicode)
│       ├── embedding_service.py # Lazy-loaded CPU Qwen3-Embedding-0.6B wrapper + validation + unload()
│       ├── embedding_pipeline.py# Coordinates chunk -> embed -> ChromaDB -> SQLite status machine
│       ├── document_service.py  # SHA-256 lookup, real stats reconciliation, safe multi-store delete
│       └── vector_store.py      # Persistent ChromaDB collection `pagesage_documents` + guards
├── static/
│   ├── index.html               # Bright SaaS app shell (7 views, sidebar, topbar, modal, toasts)
│   ├── css/
│   │   ├── variables.css        # Design tokens (palette, gradients, fonts, shadows, radii)
│   │   ├── base.css             # Reset, typography, focus rings, scrollbars
│   │   ├── layout.css           # Ambient blobs, glass sidebar, topbar, grid helpers
│   │   ├── components.css       # Cards, hero, KPI tiles, buttons, pills, modal, toasts, skeletons
│   │   ├── animations.css       # Lightweight GPU keyframes, scroll reveals, reduced-motion guard
│   │   └── responsive.css       # Desktop, laptop, tablet, mobile drawer breakpoints
│   ├── js/
│   │   ├── app.js               # Hash routing, sidebar/drawer, IntersectionObserver, health refresh
│   │   ├── api.js               # Centralized FastAPI client + API_CAPABILITIES honesty flags
│   │   └── ui.js                # XSS-safe DOM builders, toast, confirm modal, skeletons, formatBytes
│   └── assets/
│       └── icons/
│           └── logo.svg         # Gradient open-book + spark brand logo
├── tests/
│   ├── test_health.py           # 4 automated pytest checks (DB, health, index, static assets/MIME)
│   ├── test_chunker.py          # 8 automated pytest checks (chunker, tables, Unicode, DB migration/recovery)
│   ├── test_embeddings.py       # 4 deterministic mocked tests for EmbeddingService
│   ├── test_vector_store.py     # 4 real persistent ChromaDB tests (incl. 5-step multi-PDF + restart)
│   └── test_embedding_pipeline.py # 5 end-to-end pipeline, safe delete, partial failure & API tests
├── data/                    # Runtime folder (git-ignored; created automatically at startup)
│   ├── uploads/             # Empty right now (future validated PDFs)
│   ├── processed/           # Empty right now (future structured JSON outputs)
│   ├── images/              # Empty right now (future extracted figures/images)
│   ├── temp/                # Empty right now (temporary upload staging)
│   ├── chroma_db/           # Empty right now (future persistent ChromaDB collection)
│   └── pagesage.db          # SQLite metadata database (5 tables; Phase 3 columns migrated)
├── .venv/                   # Python 3.13.3 virtual environment (git-ignored)
├── .env.example             # Template of configurable environment variables
├── .gitignore               # Keeps venv, data, caches, logs, secrets, and models out of Git
├── requirements.txt         # Phase 1 + Phase 2 Python dependencies
├── README.md                # Quick setup, run instructions, and known limitations
├── PROJECT_OVERVIEW.md      # This master guide (beginner-friendly + complete map)
├── PROJECT_REFERENCE.txt    # Detailed technical code & function reference
└── COMMAND_LOG.txt          # Honest audit log of every command actually executed
```

*(Note: No `app/services/`, `app/utils/`, `app/api/documents.py`, or `app/api/chat.py` exist yet — those will be added in later steps.)*

---

## 4. Real Hardware & Environment Measured So Far

| Item | Verified Measurement / Finding |
| --- | --- |
| OS | Windows (PowerShell 5.1) |
| Total System RAM | **15.85 GB** (`psutil.virtual_memory().total`) |
| Available RAM during Step 1 check | **4.73 GB** (`psutil.virtual_memory().available`) |
| Process RAM after importing FastAPI + PyMuPDF + PyMuPDF4LLM + Pillow | **77.51 MB** RSS |
| Python used in `.venv` | **Python 3.13.3** (`C:\Python313\python.exe`). System default is Python 3.14.3; Python 3.11 is not installed. |
| Tesseract OCR | **Not detected** on `PATH` or default `Program Files` paths (reported honestly as `available: false` in `/api/health`) |
| Ollama | Found at `C:\Users\user\AppData\Local\Programs\Ollama\ollama.exe` (not used until Phase 5) |
| Workspace location | Inside `OneDrive\Desktop\PageSage AI` — `DATA_DIR` is configurable via `.env` in case OneDrive locks SQLite files later |

---

## 5. Technology Stack & Dependencies

### Currently Installed in `.venv` (Phase 1 + Phase 2)

| Package | Installed Version | Simple Explanation of Why It Exists |
| --- | --- | --- |
| `fastapi` | `0.168.4` | Web framework that maps URLs (like `/api/health`) to Python functions and builds `/docs` automatically. |
| `uvicorn` | `0.58.0` | Local web server that runs the FastAPI app on `127.0.0.1:8000`. |
| `python-multipart` | `0.0.37` | Lets FastAPI accept uploaded files (`UploadFile`) in Phase 2 Step 9. |
| `pydantic` | `2.14.4` | Validates inputs and guarantees consistent JSON shapes for API responses. |
| `python-dotenv` | `1.2.4` | Reads settings from an optional `.env` file into Python environment variables. |
| `pymupdf` | `2.3` | Fast PDF library used to inspect, read, render pages, and detect tables/images. *(Note: `pymupdf 2.3` automatically pulled `pymupdf-layout 2.3` and `onnxruntime 1.32.0` as sub-dependencies.)* |
| `pymupdf4llm` | `2.3` | Helper built on PyMuPDF to convert PDF pages into structured Markdown (headings, lists, tables). |
| `pytesseract` | `0.3.13` | Python wrapper that calls the external Tesseract OCR executable. |
| `Pillow` | `13.0.0` | Python image library for opening, converting, and preprocessing page/figure images before OCR. |
| `psutil` | `7.2.2` | Measures real RAM usage (system RAM and current Python process memory). |
| `pytest` | `9.2.0` | Automated testing runner. |
| `httpx` | `0.29.0` | Async HTTP client used by `tests/test_health.py` to test FastAPI routes directly via `ASGITransport`. |
| Built-in `sqlite3` | Python stdlib | Local file-based database requiring zero extra servers or installations. |

*(Important note discovered in Step 1: Importing `fitz` now emits a `FutureWarning` in PyMuPDF 2.3 recommending `import pymupdf`. We already updated `app/api/health.py` to use `import pymupdf`.)*

### Planned for Later Phases (NOT Installed Yet)
- Phase 3: `Qwen3-Embedding-0.6B` runtime + `chromadb`
- Phase 4: `rank-bm25` + Reciprocal Rank Fusion (pure Python math)
- Phase 5: Ollama HTTP calls for `Qwen3-1.7B`
- Phase 6: Optional `Qwen3-Reranker-0.6B`

---

## 6. Module-by-Module Deep Dive (Implemented Files Only)

### 6.1 `app/config.py`
- **Why it exists:** Keeps all settings (paths, file limits, OCR options, flags) in one place instead of scattering hardcoded numbers across files.
- **How it connects:** Imported by `app/main.py` and `app/api/health.py` (and future services).
- **Important module variables:**
  - `PROJECT_ROOT`: `Path` pointing to `PageSage AI/`.
  - `settings`: Module-level `Settings` instance built by `load_settings()` at import time.
- **Class `Settings` (frozen dataclass):**
  - Immutable snapshot of config values (`app_name`, `app_host`, `app_port`, `log_level`, `data_dir`, `max_upload_size_mb=25`, `max_pages=300`, `processing_concurrency=1`, `ocr_dpi=200`, `ocr_max_dpi=300`, `ocr_languages="eng"`, `ocr_confidence_threshold=65.0`, `tesseract_cmd=""`, `min_image_dimension_px=80`, `enable_image_ocr=True`, `enable_pymupdf4llm_eval=True`).
  - Computed properties: `max_upload_size_bytes`, `uploads_dir`, `processed_dir`, `images_dir`, `temp_dir`, `db_path`, `static_dir`.
- **Functions:**
  - `_get_bool(name: str, default: bool) -> bool`: Parses env strings (`1/true/yes/on`).
  - `_get_int(name: str, default: int) -> int`: Parses integer env vars safely.
  - `_get_float(name: str, default: float) -> float`: Parses float env vars safely.
  - `load_settings() -> Settings`: Resolves relative `DATA_DIR` against `PROJECT_ROOT`, clamps limits to safe minimums (e.g. `ocr_dpi <= ocr_max_dpi`), and returns `Settings`.
  - `ensure_directories(cfg: Settings) -> None`: Creates `data/`, `uploads/`, `processed/`, `images/`, and `temp/` if missing. Called by `app/main.py` lifespan and `tests/test_health.py`.

### 6.2 `app/database.py`
- **Why it exists:** Manages SQLite connections, table creation, crash recovery, and health checks using Python's built-in `sqlite3`.
- **How it connects:** Called by `app/main.py` (startup), `app/api/health.py` (health check), and `tests/test_health.py`.
- **Functions:**
  - `utc_now_iso() -> str`: Returns current UTC timestamp in ISO-8601 format.
  - `get_connection(db_path: Path)` (context manager): Opens a short-lived connection with `sqlite3.Row` (column lookup by name), `PRAGMA foreign_keys = ON` (enables cascading deletes), auto-commit on success, auto-rollback on error, and guaranteed `.close()`.
  - `init_db(db_path: Path) -> None`: Enables `PRAGMA journal_mode = WAL` and creates 4 tables + 3 indexes (`IF NOT EXISTS`).
  - `recover_interrupted_jobs(db_path: Path) -> int`: Finds any document row stuck with `processing_status = 'processing'` on server startup (e.g., after a crash) and marks it `'failed'` with a clear user-facing error message. Returns the number of updated rows.
  - `check_db_health(db_path: Path) -> dict[str, Any]`: Runs `SELECT 1` and counts rows in `documents`; returns `{"status": "ok", "document_count": int}`.

### 6.3 Database Schema (Implemented Tables in `data/pagesage.db`)

| Table | Purpose | Key Columns & Relationships |
| --- | --- | --- |
| `documents` | One row per uploaded PDF | `document_id` (PK), `original_filename`, `stored_filename`, `file_hash` (UNIQUE SHA-256), `file_size_bytes`, `total_pages`, `processing_status`, `native_pages`, `ocr_pages`, `hybrid_pages`, `table_count`, `image_count`, `warning_count`, `processing_duration_ms`, `peak_memory_mb`, `error_message`, `metadata_json`, `created_at`, `processed_at`, `updated_at` |
| `pages` | Per-page extraction summary | `id` (PK), `document_id` (FK → `documents` ON DELETE CASCADE), `page_number`, `rotation_degrees`, `extraction_method`, `char_count`, `word_count`, `ocr_triggered`, `ocr_confidence`, `table_count`, `image_count`, `warning_count`, `UNIQUE(document_id, page_number)` |
| `images` | References to extracted images/figures | `PRIMARY KEY (document_id, image_id)`, FK → `documents` ON DELETE CASCADE, `page_number`, `relative_ref`, `width`, `height`, `sha256`, `caption_nearby`, `visual_type`, `ocr_confidence`, `visual_analysis_performed` |
| `warnings` | Extraction, OCR, table, or image warnings | `id` (PK), `document_id` (FK → `documents` ON DELETE CASCADE), `page_number`, `stage`, `message`, `created_at` |

### 6.4 `app/schemas.py`
- **Why it exists:** Defines strict Pydantic v2 models so API responses always follow a documented JSON contract.
- **Classes:**
  - `ComponentStatus(BaseModel)`: `available: bool`, `version: Optional[str]`, `details: dict[str, Any]`.
  - `HealthResponse(BaseModel)`: `app_name`, `status` (`"ok"`, `"degraded"`, or `"error"`), `phase`, component statuses (`database`, `pymupdf`, `pymupdf4llm`, `pillow`, `tesseract`), `process_memory_mb`, `limits`.
  - `ErrorResponse(BaseModel)`: Safe generic error shape (`error`, `detail`).

### 6.5 `app/api/health.py`
- **Why it exists:** Lets the user and frontend confirm which local dependencies are really working before uploading documents.
- **Endpoint:** `GET /api/health` → `HealthResponse`.
- **Helper functions:**
  - `_check_database()`: Calls `check_db_health(settings.db_path)`.
  - `_check_pymupdf()`: Imports `pymupdf` and reads `VersionBind`.
  - `_check_pymupdf4llm()`: Imports `pymupdf4llm` and reads package version via `importlib.metadata.version`.
  - `_check_pillow()`: Imports `PIL` and reads `__version__`.
  - `_check_tesseract()`: Imports `pytesseract`, checks `shutil.which("tesseract")` (or `settings.tesseract_cmd`), queries version and installed languages if present, reports missing requested languages without exposing full executable path.
  - `_get_process_memory_mb()`: Reads current Python RSS memory via `psutil`.
  - `get_health()`: Aggregates all checks. Returns `"ok"` if core + Tesseract are ready, `"degraded"` if core is ready and Tesseract is missing, or `"error"` if core fails.

### 6.6 `app/main.py`
- **Why it exists:** Wires FastAPI together so Uvicorn has a single entry point (`app.main:app`).
- **Key parts:**
  - `lifespan(_app)`: On startup runs `ensure_directories(settings)`, `init_db(settings.db_path)`, and `recover_interrupted_jobs(settings.db_path)`. Logs startup and shutdown.
  - `app`: FastAPI instance (`title="PageSage AI"`, `version="0.2.1"`).
  - `unhandled_exception_handler(request, exc)`: Catches unexpected exceptions, logs details *only* server-side, returns safe HTTP `500` JSON without stack traces or file paths.
  - Router registration: `app.include_router(health_router)`.
  - Static files: Mounts `/static` if `static/` exists.
  - `serve_index()` (`GET /`): Returns `static/index.html` via `FileResponse`.

### 6.7 Frontend Architecture (Step F1 — Implemented Files)
- **Theme & Typography:** Bright light-mode SaaS palette (`#F5F7FF` canvas, white cards, indigo-blue `#4F6DF5`, violet `#7C5CFA`, cyan `#06B6D4`, mint `#10B981`, amber `#F59E0B`, coral `#EF4444`). Headings use **Space Grotesk**, body **Plus Jakarta Sans**, code/metrics **JetBrains Mono** (loaded from Google Fonts with local system fallbacks for offline use).
- **`static/css/` (6 modular files):** `variables.css` (design tokens), `base.css` (reset & accessible focus rings), `layout.css` (ambient background, collapsible glass sidebar, sticky topbar, view panels), `components.css` (hero, KPI tiles, buttons, status pills, honest empty/pending panels, skeletons, modal, toasts), `animations.css` (`viewEnter`, `floatSlow`, `blobDrift`, `shimmer`, `pulseDot`, `spinIcon`, `toastIn`, `.reveal`, plus `@media (prefers-reduced-motion: reduce)`), `responsive.css` (breakpoints at `1120px`, `920px` mobile drawer, `640px`).
- **`static/assets/icons/logo.svg`:** Lightweight vector brand icon.
- **`static/js/ui.js` (XSS-safe DOM & interaction helpers):**
  - `el(tag, attrs, children)`: Builds DOM elements using `textContent` / safe attributes so untrusted PDF filenames or text cannot trigger HTML injection (XSS).
  - `clearNode(container)`: Safely clears children.
  - `createStatusPill(text, tone, pulse)`: Status pills (`ok`, `warn`, `err`, `info`, `pending`).
  - `createBadge(text, tone)`: Compact tag pills.
  - `createStatePanel({ title, description, badge, actionLabel, onAction })`: Honest empty/pending panel.
  - `createSkeletonList(rows)`: Loading shimmer placeholders.
  - `showToast(message, tone, durationMs)`: Dismissible corner notifications.
  - `showConfirmModal({ title, message, confirmLabel, danger })`: Accessible Promise-based confirmation dialog (Escape / backdrop support).
  - `formatBytes(bytes)`: Human-readable byte formatting.
- **`static/js/api.js` (Single FastAPI client):**
  - `API_CAPABILITIES`: Explicit honesty flags (`health: true`, `documents/chunks/retrieval/chat/reranker: false`).
  - `ApiError`: Custom error class carrying `status`, `code`, and `isPending`.
  - `requestJson(path, options)`: Internal `fetch` wrapper returning normalized safe errors.
  - `getHealth()`: **LIVE** — calls `GET /api/health`.
  - Ready-to-wire methods (reject safely with `isPending: true` until backend implements them): `uploadDocument(file, onProgress)` (uses `XMLHttpRequest` for real upload progress %), `listDocuments()`, `getDocument(documentId)`, `getDocumentPage(documentId, pageNumber)`, `getImageUrl(documentId, imageId)`, `deleteDocument(documentId)`, `retrieveDebug(payload)`, `askQuestion(payload)`.
- **`static/js/app.js` (App shell controller):**
  - `VIEW_META`: Titles/subtitles for all 7 views (`dashboard`, `upload`, `library`, `inspection`, `playground`, `chat`, `settings`).
  - `appState`: Shared state (`activeView`, `health`, `healthError`, `lastCheckedAt`).
  - `registerViewHandler(viewId, handler)`: Plug-in hook for upcoming F2–F4 view modules.
  - `navigateTo(viewId, { updateHash })`: Switches views, highlights active nav, updates topbar title/subtitle, updates URL hash, closes mobile drawer, triggers scroll reveals, invokes view hook.
  - `refreshHealth({ notify })`: Fetches live `GET /api/health`, spins refresh icon, updates topbar pill and Dashboard snapshot (`renderBootstrapHealthSnapshot`).
  - `observeReveals()`: `IntersectionObserver` scroll-triggered reveal animation.
  - `bindShellEvents()` & `initApp()`: Wires nav, `localStorage`-persisted sidebar collapse, mobile drawer/backdrop, refresh button, and `hashchange`.
- **`static/index.html`:** Accessible app shell mounting all 7 view containers, confirm modal, toast root, and `<script type="module" src="/static/js/app.js">`. Zero fake documents or mocked results.

### 6.8 `tests/test_health.py`
- **Why it exists:** Automated verification of Step 1 and Step F1 static asset serving.
- **Helper:** `_asgi_get(path)` sends a GET request directly to the FastAPI ASGI app using `httpx.ASGITransport` + `asyncio.run(...)`.
- **Tests (all 4 passed on Python 3.13.3 in 1.70s):**
  1. `test_database_init_and_recovery(tmp_path)`: Tests schema init, empty DB count, inserting a stuck `processing` row, and verifying `recover_interrupted_jobs` flips it to `failed`.
  2. `test_health_endpoint_returns_real_status()`: Calls `GET /api/health`, asserts core deps are available, configured limits match `settings`, and no internal Windows paths (`OneDrive`, `C:\`) leak into the response.
  3. `test_index_page_served()`: Calls `GET /` and checks `200`, `text/html`, and `"PageSage AI"`.
  4. `test_static_frontend_assets_served()`: Checks HTTP `200` and proper MIME types for all 6 CSS files, 3 ES module JS files, and `logo.svg`.

### 6.9 Phase 3, Step 1 — Structure-Aware Chunker (`app/services/chunker.py`) & Additive DB Migration
- **Why it exists:** Prepares extracted Phase 2 document JSON for semantic embedding without dropping headings, sentences, table headers, Unicode characters, or page numbers.
- **Beginner concepts:**
  - *Chunk:* A smaller focused passage (~500 tokens) cut from a PDF so search finds the exact relevant paragraph instead of averaging an entire 100-page document into one blurry vector.
  - *Overlap (~75 tokens):* Repeating the last few words of chunk `N` at the start of chunk `N+1` so ideas spanning a boundary aren't cut in half.
  - *Additive migration:* Checking existing columns via `PRAGMA table_info(...)` and running `ALTER TABLE ... ADD COLUMN` only for missing ones so existing uploaded records are never deleted.
- **Functions in `app/services/chunker.py`:**
  - `estimate_tokens(text)`: Lightweight fallback estimator (`max(word_count * 1.3, char_count / 4)`) used when no Qwen3 tokenizer is loaded.
  - `_split_paragraphs(text)`: Splits on blank lines while preserving Unicode.
  - `_split_long_block(block, max_tokens, count_tokens)`: Breaks oversized paragraphs on sentence boundaries (including Devanagari danda `।`), falling back to word slicing only if one sentence alone exceeds `max_tokens`.
  - `_tail_overlap(text, overlap_tokens, count_tokens)`: Grabs ~`overlap_tokens` trailing words cleanly without slicing words.
  - `_split_markdown_table(table_markdown, max_tokens, count_tokens, section_heading)`: Keeps tables intact; if oversized, splits row-by-row while repeating the header + separator row on every split chunk!
  - `_select_page_text(page)`: Prefers `structured_content`, then `cleaned_content`, then `raw_content`.
  - `_build_chunk_id(document_id, chunk_index)`: Returns deterministic `<doc_id>_chunk_0001`.
  - `chunk_document(document_data, *, target_tokens=500, overlap_tokens=75, min_tokens=40, max_tokens=650, token_counter=None) -> list[ChunkRecord]`: Main entry point producing ordered `ChunkRecord` objects with `page_number`, `page_range`, `section_heading`, `content_type` (`text`/`ocr`/`table`), and `extraction_method`.
- **New Phase 3 Pydantic schemas (`app/schemas.py`):** `ChunkRecord` (includes `.to_chroma_metadata()` enforcing scalar-only Chroma types), `DocumentEmbeddingStatus`, `StorageStatsResponse`, `DeleteDocumentResponse`.
- **Database upgrade (`app/database.py`):** Added `_ensure_column()`, 6 new `documents` columns (`chunk_count`, `stored_embedding_count`, `embedding_model`, `embedding_version`, `embedding_duration_ms`, `deletion_status`), new `chunks` table (lightweight catalog — NO vectors stored in SQLite), and updated `recover_interrupted_jobs()` so `'deleting'` becomes `'cleanup_failed'` and `'extracting'/'chunking'/'embedding'/'storing'` become `'failed'`.

### 6.10 Phase 3, Step 2 — Persistent ChromaDB Vector Store (`app/services/vector_store.py`)
- **Why it exists:** Stores chunk text, 1024-dim normalized vectors, and metadata permanently on disk inside **`data/chroma_db/`** using **one single collection (`pagesage_documents`)** so uploaded PDFs accumulate safely across restarts instead of overwriting each other.
- **Beginner concepts:**
  - *Vector:* A list of floating-point numbers representing text meaning.
  - *Vector database (ChromaDB):* A specialized local store built to search millions of vectors by direction/meaning (`cosine` similarity) while keeping metadata filters (`document_id`, `subject`).
  - *Collection:* Like a table in SQL — we intentionally keep **one** collection (`pagesage_documents`) for all PDFs and tag each chunk with `document_id`.
  - *Persistence:* Saving vectors to disk (`PersistentClient` + `data/chroma_db/`) so restarting FastAPI or rebooting Windows does not erase them.
  - *Model/version guard:* Refusing to add vectors from a different model/dimension/version into an existing non-empty collection so scores never become meaningless.
- **Class `VectorStore`:**
  - `__init__(persist_dir, *, collection_name, embedding_model, embedding_version, embedding_dim, normalized)`
  - `_ensure_open()`: Lazily opens `chromadb.PersistentClient(allow_reset=False, anonymized_telemetry=False)` and runs `get_or_create_collection(..., metadata={"hnsw:space": "cosine", ...})`.
  - `_validate_collection_compatibility(collection)`: Blocks mixing incompatible `embedding_model`, `embedding_version`, `embedding_dim`, or `normalized` settings on non-empty collections.
  - `_validate_vector(vector, chunk_id)`: Checks exact dimension and rejects `NaN`/`Inf`.
  - `_validate_metadata(metadata, chunk_id)`: Checks required citation keys and enforces Chroma-safe scalar types (`str`, `int`, `float`, `bool`).
  - `upsert_chunks(chunks, embeddings) -> int`: Rejects duplicate IDs in batch, validates every vector/metadata, upserts ONLY the given chunks (never touches other PDFs).
  - `count_total() -> int`, `count_by_document(document_id) -> int`, `get_by_document(document_id, include_embeddings=False)`, `get_document_ids() -> list[str]`.
  - `query_by_vector(query_vector, *, n_results=5, document_ids=None, subject=None)`: Minimal vector query supporting all PDFs, one PDF, multiple PDFs (`$in`), or subject filter (ready for Phase 4).
  - `delete_document(document_id) -> int`: Deletes ONLY records matching `where={"document_id": document_id}` and verifies `0` remain afterward. Never deletes or resets the collection.
  - `get_stats() -> dict`, `close() -> None`.
- **Exception:** `VectorStoreError(RuntimeError)`.

### 6.11 Phase 3, Step 3 — CPU Embedding Service (`app/services/embedding_service.py`)
- **Why it exists:** Manages `Qwen/Qwen3-Embedding-0.6B` safely on a 16 GB RAM CPU-only laptop — lazy-loaded once, serialized with a lock, batched, validated, and unloadable.
- **Beginner concepts:**
  - *Embedding & Dimensions:* Turning text into `1024` numbers representing meaning (e.g. `"delivery cost"` and `"shipping fee"` point in nearly the same direction).
  - *Normalization:* Scaling every vector to length `1.0` so cosine similarity reduces to comparing direction only.
  - *Left padding:* Because Qwen3-Embedding is a decoder model using the *last* token's state, shorter sentences in a batch are padded on the left (`padding_side="left"`).
  - *Batch processing:* Encoding `4` chunks at a time balances RAM usage vs. speed on CPU.
  - *Query vs. Document consistency:* Documents encode without `prompt_name`; future Phase 4 queries pass `prompt_name="query"` using the **exact same model, dimension, and normalization**.
- **Class `EmbeddingService`:**
  - `is_loaded` (property), `get_config_summary() -> dict`.
  - `_default_loader()`: Loads `SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", tokenizer_kwargs={"padding_side": "left"})` and caps `max_seq_length`.
  - `load()`, `unload()` (drops reference + `gc.collect()`).
  - `count_tokens(text) -> int`: Uses loaded model tokenizer when resident; falls back to `estimate_tokens` without forcing model download.
  - `_validate_vectors(raw_vectors, expected_count)`: Checks count, dimension (`1024`), and finiteness (no `NaN`/`Inf`).
  - `_encode_batch(texts, *, prompt_name)`: Serializes `model.encode(...)` under `self._lock`.
  - `encode_documents(texts, *, on_batch_done=None)`: Batched document encoding (`prompt_name=None`).
  - `encode_query(query)`: Single query encoding (`prompt_name="query"`).
- **Exception:** `EmbeddingError(RuntimeError)`.

### 6.12 Phase 3, Step 4 — Pipeline, Safe Multi-Store Deletion & Storage API
- **`app/services/embedding_pipeline.py` (`EmbeddingPipeline`):**
  - Orchestrates `chunking` → `embedding` → `storing` → `completed` (or `failed` with exact error + `chunks.embedding_status = 'failed'`).
  - `_get_existing_document(document_id)`: Verifies metadata row exists in SQLite before creating any vectors.
  - `_replace_pending_chunk_rows(db_path, doc_id, chunks)` & `_mark_chunks_status(...)`: Keeps lightweight SQLite `chunks` catalog synced without duplicating vectors.
  - `_remove_stale_chroma_chunks(doc_id, keep_ids)`: Safe replacement — removes stale chunk IDs **only after** new chunks upsert cleanly.
  - `process_document(document_data)` & `process_document_from_json(json_path)`: Measures real duration (`embedding_duration_ms`) and RAM (`peak_memory_mb`), verifies ChromaDB count matches chunk count, never fakes success.
- **`app/services/document_service.py` (`DocumentService`):**
  - `find_by_hash(file_hash)`: SHA-256 duplicate lookup ignoring filename differences.
  - `get_document_row(document_id)` & `get_embedding_status(document_id)`: Reads SQLite + live ChromaDB count.
  - `get_storage_stats()`: Real SQLite + ChromaDB counts + `is_consistent` cross-store check.
  - `delete_document_safely(document_id, *, uploads_dir, processed_dir, images_dir)`: Marks `deleting` → deletes ONLY this doc from ChromaDB → deletes PDF/JSON/image folder with `_is_within()` path-traversal guard → deletes SQLite row (`ON DELETE CASCADE`). If *any* step fails, keeps the SQLite row marked `cleanup_failed` with explicit errors.
- **`app/api/storage.py`:**
  - Lazy singleton factories (`get_vector_store`, `get_embedding_service`, `get_document_service`, `get_embedding_pipeline`) so startup never loads the 0.6B model.
  - **`GET /api/storage/stats`** → `StorageStatsResponse` (real DB & Chroma counts).
  - **`GET /api/documents/{document_id}/embedding-status`** → `DocumentEmbeddingStatus` (`400` invalid ID, `404` missing).
  - **`POST /api/documents/{document_id}/embed`** → triggers/retries `process_document_from_json()`.
  - **`DELETE /api/documents/{document_id}`** → `DeleteDocumentResponse` (`500` with details if `cleanup_failed`).
- **Wired into:** `app/main.py` (`storage_router`) and `static/js/api.js` (`API_CAPABILITIES.storageStats = true`, `getStorageStats()`, `getDocumentEmbeddingStatus()`, `triggerDocumentEmbedding()`).

---

## 7. Data Flow (Currently Implemented vs. Complete Target Flow)

### Implemented Right Now (Step 1)
```text
Browser (static/index.html)
  └── fetch("/api/health")
        └── FastAPI (app/main.py)
              └── health_router (app/api/health.py)
                    ├── check_db_health() -> data/pagesage.db (app/database.py)
                    ├── import pymupdf / pymupdf4llm / PIL / pytesseract
                    ├── shutil.which("tesseract")
                    └── psutil.Process().memory_info().rss
              └── HealthResponse JSON (app/schemas.py)
Browser renders real status badges
```

### Target End-to-End Architecture (NOT Implemented Yet — Planned for Later Steps/Phases)
1. **Phase 2 (Steps 2–10 — Pending):** Upload PDF → Validate (ext, MIME, `%PDF-`, 25 MB, SHA-256, integrity, encryption, 300 pages) → Save to `data/uploads/` → Page-by-page PyMuPDF / PyMuPDF4LLM extraction → Table extraction (`find_tables()` + Markdown) → Image extraction (dedup, filter, captions, optional OCR) → Quality-gated Tesseract OCR fallback → Conservative cleaning (`raw`, `cleaned`, `structured`) → Atomic JSON (`data/processed/<doc_id>.json`) + SQLite metadata → Frontend upload, list, preview, warnings, delete.
2. **Phase 3 (Pending):** Page-preserving chunking → `Qwen3-Embedding-0.6B` embeddings → Persistent **ChromaDB** vector store.
3. **Phase 4 (Pending):** **BM25** keyword search (`rank-bm25`) + **ChromaDB** semantic search → **Reciprocal Rank Fusion (RRF)** hybrid ranking → Evidence threshold check.
4. **Phase 5 (Pending):** Grounded prompt with `[Source: file, Page X]` tags → Local **Ollama** (`Qwen3-1.7B`) → Answer + structured citations (or honest "not found" response).
5. **Phase 6 (Pending):** Optional **`Qwen3-Reranker-0.6B`** + retrieval & latency benchmark script.
6. **Phase 7 (Pending):** Full chat UI, clickable source excerpts, history, and end-to-end polish.

---

## 8. Configuration Variables (`.env.example` → `app/config.py`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `PageSage AI` | Display name in API & docs |
| `APP_HOST` | `127.0.0.1` | Bind locally only (privacy/security) |
| `APP_PORT` | `8000` | Local HTTP port |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `DATA_DIR` | `data` | Runtime storage folder (can point outside OneDrive) |
| `MAX_UPLOAD_SIZE_MB` | `25` | Max PDF upload size (enforced starting Step 2) |
| `MAX_PAGES` | `300` | Max page count (enforced starting Step 2) |
| `PROCESSING_CONCURRENCY` | `1` | Sequential processing for 16 GB CPU laptop |
| `OCR_DPI` | `200` | Default render DPI for OCR pages |
| `OCR_MAX_DPI` | `300` | Upper cap for OCR render DPI |
| `OCR_LANGUAGES` | `eng` | Tesseract language code(s), e.g. `eng+guj+hin` |
| `OCR_CONFIDENCE_THRESHOLD` | `65.0` | Threshold below which OCR warnings/retries trigger |
| `TESSERACT_CMD` | *(empty)* | Optional path to `tesseract.exe` if not on `PATH` |
| `MIN_IMAGE_DIMENSION_PX` | `80` | Skip tiny decorative images below this size |
| `ENABLE_IMAGE_OCR` | `true` | Toggle OCR on text-bearing embedded images |
| `ENABLE_PYMUPDF4LLM_EVAL` | `true` | Toggle PyMuPDF4LLM structured Markdown/table eval |

---

## 9. Security & Error-Handling Principles (Current + Planned)

- **Implemented now:**
  - Server binds to `127.0.0.1` by default (never exposed to LAN/internet).
  - Global exception handler catches unexpected errors and returns generic JSON (`ErrorResponse`) without stack traces or Windows file paths.
  - `GET /api/health` explicitly hides full executable/database paths (verified by `test_health_endpoint_returns_real_status`).
  - SQLite queries use parameterized placeholders (`?`) and foreign key cascading deletes.
  - `.gitignore` excludes `.env`, `data/`, `.venv/`, logs, caches, and future model weights.
- **Planned (Step 2+):**
  - Streaming upload size cap, extension + MIME + `%PDF-` signature check (note: *not* full malware scanning), SHA-256 duplicate check, UUID stored filenames, path traversal protection, encrypted PDF rejection, temp file cleanup, and no execution of embedded PDF content.

---

## 10. How to Install, Run, and Test

```powershell
# 1. Create virtual environment (already done in Step 1 with Python 3.13)
py -3.13 -m venv .venv

# 2. Install Phase 1 + Phase 2 dependencies (already done)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run automated tests
.\.venv\Scripts\python.exe -m pytest tests/test_health.py -v

# 4. Start the local server
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Web UI: `http://127.0.0.1:8000`
- Health JSON: `http://127.0.0.1:8000/api/health`
- API docs: `http://127.0.0.1:8000/docs`

---

## 11. Known Limitations & Open Risks

- **No upload/extraction yet:** Only Step 1 bootstrap is implemented so far.
- **Tesseract OCR missing:** Must be installed on Windows (plus `guj`/`hin` traineddata if multilingual OCR is desired) before real OCR tests in Step 5.
- **Available RAM tight:** Observed **4.73 GB free** out of **15.85 GB** during testing (normal while browser/IDE are open), reinforcing strict single-model, page-by-page processing.
- **Python 3.13 vs. 3.11:** Phase 2 wheels installed cleanly on Python 3.13.3, but Phase 3 ML wheels (`chromadb`, `torch`, etc.) should be checked when we get there.
- **OneDrive folder:** Project lives under `OneDrive\Desktop\PageSage AI`; if SQLite WAL files hit sync locks, set `DATA_DIR` to a local non-OneDrive folder in `.env`.
- **No semantic vision model:** When Step 6 preserves charts/diagrams, Tesseract can only read embedded text — it cannot semantically understand visual charts.

---

## 12. Change History

- **2026-12-25 — Phase 2, Step 1:** Created initial bootstrap (`.gitignore`, `.env.example`, `requirements.txt`, `app/__init__.py`, `app/api/__init__.py`, `app/config.py`, `app/database.py`, `app/schemas.py`, `app/api/health.py`, `app/main.py`, `static/index.html`, `tests/test_health.py`, `README.md`, `PROJECT_OVERVIEW.md`, `PROJECT_REFERENCE.txt`, `COMMAND_LOG.txt`). Switched `app/api/health.py` from deprecated `fitz` to `pymupdf` and read `pymupdf4llm` version via `importlib.metadata`. Verified 3/3 pytest tests pass in 1.13s.
- **2026-12-25 — Frontend Step F1:** Replaced dark placeholder `static/index.html` with a bright, modern, glassmorphic AI SaaS app shell: 6 modular CSS files (`variables.css`, `base.css`, `layout.css`, `components.css`, `animations.css`, `responsive.css`), `logo.svg`, and 3 ES module JS files (`ui.js` XSS-safe helpers, `api.js` centralized FastAPI client with `API_CAPABILITIES` honesty flags, `app.js` routing/drawer/health/scroll-reveal controller). Added `test_static_frontend_assets_served` to `tests/test_health.py` (`4 passed in 1.70s`). Zero backend files changed.
- **2026-12-25 — Phase 3, Step 1:** Extended `.env.example`, `app/config.py` (ChromaDB/embedding/chunking vars + `chroma_dir`), `app/database.py` (additive migration: 6 `documents` columns, `chunks` table, updated `recover_interrupted_jobs`), and `app/schemas.py` (`ChunkRecord`, `DocumentEmbeddingStatus`, `StorageStatsResponse`, `DeleteDocumentResponse`). Created `app/services/__init__.py`, `app/services/chunker.py`, and `tests/test_chunker.py`. Verified `12 passed in 1.52s` and safely migrated real `data/pagesage.db` + created `data/chroma_db/`.
- **2026-12-25 — Phase 3, Step 2:** Updated `requirements.txt` and installed CPU-only `torch==2.16.0+cpu` (132 MB wheel), `chromadb==1.5.9`, `transformers==5.27.1`, and `sentence-transformers==6.3.0` cleanly on Python 3.13.3 Windows. Created `app/services/vector_store.py` (persistent single collection `pagesage_documents`, `allow_reset=False`, model-version mismatch guard, metadata/vector validation, multi-PDF retention, document-specific deletion) and `tests/test_vector_store.py` (mandatory 5-step multi-PDF + restart persistence + individual delete test). Verified `16 passed in 14.95s`.
- **2026-12-25 — Phase 3, Step 3:** Created `app/services/embedding_service.py` (thread-locked, lazy-loaded CPU `Qwen/Qwen3-Embedding-0.6B` wrapper with left-padding, batched `encode_documents()`, `encode_query(prompt_name="query")`, vector validation, `count_tokens()`, and `unload()`) and `tests/test_embeddings.py` (4 deterministic mocked tests). Verified `20 passed in 6.65s`. Note: actual ~1.2 GB Hugging Face model weights have NOT been downloaded yet.
- **2026-12-25 — Phase 3, Step 4:** Created `app/services/embedding_pipeline.py`, `app/services/document_service.py`, `app/api/storage.py`, and `tests/test_embedding_pipeline.py` (originally `test_phase3_pipeline.py`). Wired `storage_router` in `app/main.py` and added live storage API helpers in `static/js/api.js`. Updated `README.md`. Verified `25 passed in 12.69s`.
- **2026-12-25 — Cleanup:** Renamed `tests/test_phase3_pipeline.py` to `tests/test_embedding_pipeline.py` for clean, phase-agnostic Git history. Re-verified pytest passes.
- **2026-12-25 — Live Browser Testing Integration (Phases 2 + 3 + UI):** Built `app/utils/__init__.py`, `app/utils/file_utils.py`, `app/services/file_validator.py`, `app/services/text_cleaner.py`, `app/services/ingestion_service.py`, `app/api/documents.py`, added `GET /api/documents/{id}/chunks` (with NumPy `is not None` fix!) in `app/api/storage.py`, wired `documents_router` in `app/main.py`, created `static/css/views.css` + 5 live JS view modules (`dashboard.js`, `settings.js`, `upload.js`, `documents.js`, `inspection.js`), updated `static/index.html`, `static/js/app.js`, `static/js/api.js`, `tests/test_health.py`, and added `tests/test_pdf_ingestion.py`. Verified `26 passed in 14.31s`.
- **2026-12-26 — Phase 4, Step 4.1:** Verified cached `Qwen/Qwen3-Embedding-0.6B` `config_sentence_transformers.json` (`prompt_name="query"` + `cosine`, no double-prefix). Installed `rank-bm25==0.2.2` (`--no-deps`), updated `requirements.txt`, `.env.example`, `app/config.py` (Phase 4 retrieval settings), `app/schemas.py` (`RetrievalRequest`, `RetrievedChunk`, `RetrievalCounts`, `RetrievalTimings`, `RetrievalResponse`, `RetrievalHealthResponse`), and added batched `iter_all_chunks()` to `app/services/vector_store.py`. Verified `26 passed in 18.67s`.
- **2026-12-26 — Phase 4, Step 4.2:** Created pure, framework-free `app/services/rrf_fusion.py` (`RankedCandidate`, `_deduplicate_ranking`, `fuse_with_rrf`) and `tests/test_rrf_fusion.py` (hand-calculated formula verification, dedup, single-sided/empty sets, stable tie-breaking, custom `k`). Verified `4 passed in 0.87s`.
- **2026-12-26 — Phase 4, Step 4.3:** Created `app/services/bm25_retriever.py` (Unicode-aware tokenizer preserving `C++`, `C#`, `HTTP/2`, `GPT-4`, `Python 3.11`, `100%`, `₹540`, Gujarati, Hindi; atomic immutable snapshot swap; filter-before-top-K; batched ChromaDB rebuild) and `tests/test_bm25_retrieval.py`. Caught and fixed real `BM25Okapi` negative-IDF bug on small corpora by switching to `BM25Plus` + token-overlap check. Verified `5 passed in 4.11s`.
- **2026-12-26 — Phase 4, Step 4.4:** Created `app/services/dense_retriever.py` (`DenseSearchResult`, `DenseRetriever` reusing existing `EmbeddingService.encode_query()` + `VectorStore.query_by_vector()`) and `tests/test_dense_retrieval.py`. Verified `3 passed in 4.75s`.
- **2026-12-26 — Phase 4, Step 4.5:** Created `app/services/retrieval_service.py` (completed-only gate, Dense+BM25+RRF orchestration, actual timings, honest degraded modes), `app/api/retrieval.py` (`POST /api/retrieval/search`, `GET /api/retrieval/health`), and `tests/test_hybrid_retrieval.py` (mandatory 7-step multi-PDF integration test). Wired startup BM25 rebuild in `app/main.py` and refresh hooks in `app/api/storage.py`. Verified full suite: `41 passed in 23.87s`.
- **2026-12-26 — Phase 4, Step 4.6 (Phase 4 Complete):** Created `static/js/rag-playground.js` (live `POST /api/retrieval/search` + `GET /api/retrieval/health` UI with PDF multi-select, raw distance/BM25 scores, RRF score, timings, honest degraded warnings) and `scripts/eval_retrieval.py` (Precision@K, Recall@K, MRR comparing Dense vs. BM25 vs. Hybrid; supports `--real-model`). Wired into `static/js/api.js`, `static/js/app.js`, `static/index.html`, `tests/test_health.py`, and `README.md`. Verified `41 passed in 15.77s` and `eval_retrieval.py --k 3` Exit 0.
- **2026-12-26 — Phase 5, Step 5.1:** Extended `.env.example`, `app/config.py` (Ollama URL, `qwen3:1.7b`, temp `0.2`, `max_output_tokens=1024`, `context_window=4096`, `timeout=120`, `think=false`, `concurrency=1`, `keep_alive=5m`), and `app/schemas.py` (`ChatAskRequest`, `CitationItem`, `RetrievalSummary`, `OllamaMetrics`, `GenerationSummary`, `ChatTimings`, `ChatAnswerResponse`, `ChatHealthResponse`). Verified `tests/test_health.py` (`4 passed in 3.14s`).
- **2026-12-26 — Phase 5, Step 5.2:** Created `app/services/context_builder.py` (dynamic token budget, dedup, `S1`/`S2` labels, dropped-chunk warnings), `app/services/prompt_builder.py` (`GROUNDED_SYSTEM_PROMPT` + `<evidence>` untrusted-data framing), `app/services/citation_service.py` (regex extraction, backend-only validation, dedup, fabricated-label rejection), `tests/test_context_and_prompt.py`, and `tests/test_citation_service.py`. Verified `6 passed in 0.94s`.
- **2026-12-26 — Phase 5, Step 5.3:** Created `app/services/ollama_client.py` (async `httpx.AsyncClient` for local `/api/chat` & `/api/tags`, top-level `think: false`, CPU options, typed exceptions, nanosecond→ms metrics, defensive `<think>` stripping) and `tests/test_ollama_client.py`. Verified `3 passed in 0.88s`.
- **2026-12-26 — Phase 5, Step 5.4:** Created `app/services/answer_pipeline.py` (non-blocking `asyncio.to_thread` retrieval, empty-evidence short-circuit, `Semaphore(1)` concurrency guard, abstention detection, citation validation), `app/api/chat.py` (`POST /api/chat/ask`, `GET /api/chat/health`), and `tests/test_answer_pipeline.py`. Registered `chat_router` in `app/main.py`. Verified full suite: `54 passed in 17.25s`.
- **2026-12-26 — Phase 5, Step 5.5:** Created `static/js/chat.js` (XSS-safe plain-text rendering, live Ollama health bar, doc multi-select filter, double-submit lock, clickable citations jumping to exact page in Inspector, Copy/Clear, insufficient-evidence banner, real timing & tok/s badges). Updated `views.css`, `api.js`, `app.js`, `inspection.js` (supports `pageNumber`), `index.html`, and `test_health.py`. Verified `54 passed in 14.83s`.
- **2026-12-26 — Phase 5, Step 5.6 (Phase 5 Complete):** Created `scripts/eval_answers.py` (16-question answer evaluation harness separating automated citation/abstention checks from human judgment rubric). Updated `README.md`, `PROJECT_OVERVIEW.md`, `PROJECT_REFERENCE.txt`, and `COMMAND_LOG.txt`. Real `qwen3:1.7b` generation not yet executed (model not pulled locally yet).
- **2026-12-26 — Phase 6, Step 6.1:** Created pure retrieval metrics & dataset validator `app/services/retrieval_metrics.py` (`precision_at_k`, `recall_at_k`, `reciprocal_rank`, `dcg_at_k`, `ndcg_at_k`, `hit_rate_at_k`, `evaluate_single_query`, `aggregate_metrics`, `validate_dataset_dict`, `load_and_validate_dataset`), isolated 4-PDF fixture corpus `eval_data/eval_corpus.json` (16 pages → 16 real chunks via `chunk_document()`), 28-query graded (`0..3`) dataset `eval_data/retrieval_eval_dataset.json` covering all 13 query categories (including 2 absent queries excluded from averages), and `tests/test_retrieval_metrics.py` (hand-calculated math + real chunk-ID cross-check). Verified `6 passed in 1.04s`.
- **2026-12-26 — Phase 6, Step 6.2:** Upgraded `scripts/eval_retrieval.py` (preserving legacy CLI) with `--dataset`, `--dtype {auto,float32,bfloat16}`, `--candidate-k`, `--rrf-k`, `--save-json`, all 5 metrics, per-category breakdown, per-query failure report, and `psutil` RSS RAM tracking. Discovered default `torch.bfloat16` stalled past 180s on CPU, whereas explicit `torch.float32` completed in 2m25s (saved `eval_data/baseline_report.json`): Dense `nDCG@3=0.994`/`R@3=0.981`/`avg=1518.9 ms`, BM25Plus `nDCG@3=0.971`/`R@3=0.962`/`avg=0.9 ms`, Hybrid RRF `nDCG@3=0.985`/`R@3=1.000`/`P@3=0.410`/`avg=1520.0 ms`, peak RSS `2819.3 MB` (`~2.75 GB`). Full regression: `60 passed in 24.75s`.
- **2026-12-26 — Phase 6, Step 6.3:** Fixed CPU dtype in `app/services/embedding_service.py` (`torch.float32` when `device == "cpu"`, avoiding `bfloat16` stall; `tests/test_embeddings.py` `4 passed in 0.50s`). Created `scripts/benchmark_reranker.py` and ran approved real download + CPU feasibility benchmark of `Qwen/Qwen3-Reranker-0.6B` (`CrossEncoder`, `float32`, 8 candidates, `batch_size=2`): load+download `137.9s`, RSS `388.7 -> 2785.9 MB` (`+2397.2 MB`, peak `2794.7 MB`, after `del`+`gc` still `2725.4 MB`), latency `11.1 s` (`1388.1 ms/cand`) & `20.5 s` (`2566.2 ms/cand`). Clean logit separation (`+2.03` vs `-6.48` on OOP/Bio distractor; `+9.80` vs `-6.15` on `REF-12345`).
- **2026-12-26 — Phase 6, Step 6.4:** Created optional lazy `app/services/reranker_service.py` (`RerankerService`, `RerankResult`, `RerankerError`, `RerankerTimeoutError`; `float32` CPU, batch timeout checks, raw logit scoring, deterministic tie-breaker `(-score, rrf_rank, chunk_id)`, zero metadata mutation, safe `unload()`) and `tests/test_reranker_service.py` (6 mocked tests). Extended `.env.example`, `app/config.py` (`RERANKER_ENABLED=false`, `RERANKER_CANDIDATE_K=10`, `RERANKER_BATCH_SIZE=2`, `RERANKER_MAX_LENGTH=1024`, `RERANKER_TIMEOUT=120`), `app/schemas.py` (`rrf_rank`, `reranker_score`, `reranker_rank`, `reranking` ms, `reranked`, `reranker_model`), `app/services/retrieval_service.py` (safe fallback to RRF order on error with honest warning), and `app/api/retrieval.py` (`get_reranker_service()`). Fixed stale `BM25Okapi` docstrings in `app/services/bm25_retriever.py`. Full suite: `66 passed in 10.24s`.
- **2026-12-26 — Phase 6, Step 6.5:** Created `tests/test_reranker_integration.py` (5 tests: mandatory 12-step multi-PDF add/search/cross-PDF/filter/delete/restart lifecycle with reranker enabled, disabled mode never loads model, failure fallback to RRF, empty/incomplete exclusion, Phase 5 AnswerPipeline citation preservation). Upgraded `scripts/eval_retrieval.py` with `--with-reranker` / `--reranker-k`. Full suite: `71 passed in 12.55s`. Ran real 4-way comparison (`eval_data/reranker_comparison_report.json`, 26/28 queries, `K=3`, `reranker_k=6`, `float32`, peak RSS `5179.5 MB`): Dense `nDCG=0.994`/`R@3=0.981`/`410.2 ms`, BM25 `nDCG=0.971`/`R@3=0.962`/`0.5 ms`, Hybrid RRF `nDCG=0.985`/`R@3=1.000`/`P@3=0.410`/`410.9 ms`, Hybrid+Reranker `nDCG=0.994`/`R@3=0.981`/`P@3=0.397`/`7727.8 ms` (`18.8×` slower, `+2.3 GB` RSS). Decision: keep reranker optional & **disabled by default**.
- **2026-12-26 — Phase 6, Step 6.6 (Phase 6 Complete):** Added optional XSS-safe reranker debug badges/columns (`Reranker: OFF/ON`, `Rerank ms`, `RRF Rank`, `Rerank / Logit`, plus `pageNumber` jump fix) to `static/js/rag-playground.js`. Synced `README.md`, `PROJECT_OVERVIEW.md`, `PROJECT_REFERENCE.txt`, and `COMMAND_LOG.txt`. Completed backward implementation review. Final Phase 6 decision: keep Hybrid RRF active and `Qwen3-Reranker-0.6B` optional & disabled by default (`RERANKER_ENABLED=false`).
- **2026-12-26 — Phase 7 (Complete App Integration & React + Vite Redesign):** Renamed `static/` → `frontend/` (removing obsolete vanilla files; kept `logo.svg` in `frontend/public/`). Added additive SQLite tables (`conversations`, `messages`, `app_settings`, `request_metrics`) in `app/database.py`, `app/services/conversation_service.py`, `app/api/conversations.py` (conversations CRUD, validated `GET/PUT /api/settings`, real `GET /api/monitoring`), and `GET /api/documents/{id}/file` (safe inline PDF streaming). Wired live settings & conversation persistence into `app/api/chat.py` and `app/api/retrieval.py`; updated `app/main.py` to serve `frontend/dist` with safe `is_relative_to()` SPA fallback and localhost Vite CORS. Built React 18 + Vite 6 + Lucide + Framer Motion UI (`tokens.css`, `global.css`, `client.js`, `Toast.jsx`, `UiPrimitives.jsx` XSS-safe Markdown, `LandingPage.jsx` full-screen Hero + scroll reveals + live stats, `DashboardPage.jsx`, `UploadPage.jsx`, `LibraryPage.jsx`, `PdfViewerPage.jsx`, `ChatPage.jsx`, `SettingsPage.jsx`, `PlaygroundPage.jsx`, `App.jsx`). Updated `tests/test_health.py` & created `tests/test_phase7_api.py`. Verified `74 passed in 13.54s`, production Vite build green, zero browser console errors, zero 4xx/5xx, `0px` mobile overflow (`375px`).
- **2026-12-26 — Full Phase 1–7 Audit & Live Ollama E2E:** Added `tests/test_audit_phase2.py` (real PyMuPDF PDFs: Unicode/math, headers/footers, table extraction, scanned blank page, encryption, corruption, spoofed header `422`, path traversal, oversized stream `413`, duplicate SHA-256 `409`). Executed real live Ollama `qwen2.5:3b` E2E (`default qwen3:1.7b` unchanged), which caught & fixed a passive-voice abstention bug in `app/services/answer_pipeline.py` (added `could not be found` + short standalone abstention stripping spurious `[S#]` cites) and strengthened `app/services/prompt_builder.py` (sandwich reminder). Added regression test in `tests/test_answer_pipeline.py`. Verified `77 passed in 15.50s` and `45/45` browser horizontal-overflow checks (`320px`–`1920px`, `0` console errors, `0` HTTP `>= 400`).
- **2026-12-26 — Live Tesseract v5.5.6 & qwen3:1.7b Verification:** Added shared `resolve_tesseract_cmd()` auto-detect helper in `app/config.py` (checking `TESSERACT_CMD`, `PATH`, and standard Windows `Program Files\Tesseract-OCR\tesseract.exe`), reused by `app/api/health.py` and `app/services/ingestion_service.py`. Verified real image-only scanned PDF OCR extraction (`extraction_method='tesseract'`, exact text `'Invoice Reference: INV-9042 Total Payable Amount: USD 540 IT employees receive 18 annual leave days.'`) + live Ollama `qwen3:1.7b` E2E (`10.49–11.56 tok/s`, accurate `[S1]` citations, zero cross-PDF leakage, honest unanswerable abstention, **prompt injection 100% blocked**). Full suite: `77 passed in 20.36s`.
- **2026-12-26 — Auto-Indexing on Upload + `extracted_with_warnings` Fix:** Fixed `LibraryPage.jsx`, `UiPrimitives.jsx`, and `conversation_service.py` so `extracted_with_warnings` documents show the `Index` button & `Needs Indexing (Warnings)` badge. Added serialized background auto-indexing (`BackgroundTasks` + `_auto_index_lock`, `auto_index: bool = Form(True)`) to `POST /api/upload` in `app/api/documents.py` calling existing `EmbeddingPipeline` + `safe_refresh_bm25()`. Added **"Auto-index after upload"** toggle (default ON) + 3s status polling in `UploadPage.jsx`, plus 4s silent auto-refresh in `LibraryPage.jsx` during active processing. Updated `client.js`, `test_pdf_ingestion.py`, and added `test_auto_index_on_upload_runs_background_pipeline` in `test_audit_phase2.py`. Rebuilt `frontend/dist` (`17.84s`), verified `78 passed in 23.23s`, restarted live server.
- **2026-12-26 — Parallel `all-MiniLM-L6-v2` Trial & Shared Embedding Lock:** Fixed safe `prompt_name` checking in `app/services/embedding_service.py` (supports both `Qwen3-Embedding` `prompts["query"]` and MiniLM/BGE empty `prompts`). Unified `EMBEDDING_JOB_LOCK` in `app/api/storage.py` reused by `app/api/documents.py` (prevents concurrent auto-index + manual Index collisions). Benchmarked cached `all-MiniLM-L6-v2` vs `Qwen3-Embedding-0.6B` on the identical 28-query dataset (`eval_data/minilm_comparison_report.json`): `5.0×` less RAM (`564.1 MB` vs `2,822.0 MB`), `~16×` faster embedding (`71.7 ms/chunk` — `~22.5 s` projected for 314 chunks), `2×` faster warm queries (`202.8 ms` vs `410.9 ms`), `MRR=1.000`, `Hit@3=1.000`, slightly lower `nDCG@3` (`0.971` vs `0.985`). Activated MiniLM in parallel via separate `CHROMA_COLLECTION=pagesage_documents_minilm` in `.env` (old `pagesage_documents` Qwen3 collection 100% preserved). Verified `78 passed in 16.23s`.
- **2026-12-26 — Tier 1 Zero-Download Precision RAG Upgrades:** Applied four targeted upgrades without new dependencies or model downloads: (1) Smart BM25 tokenizer in `app/services/bm25_retriever.py` (`_DOTTED_ABBREV_RE` emits dot-split parts for purely alphabetic dotted tokens like `sr.no` → `sr`, `no` and `st.sidebar` → `st`, `sidebar` while keeping `3.11`/`C++`/`REF-12345` intact; query-only `_expand_query_compounds()` joins adjacent alphabetic words present in corpus vocabulary, e.g. `"side bar"` → `"sidebar"`), (2) Follow-up conversation memory in `app/services/answer_pipeline.py` (`_build_retrieval_query()`) + `app/api/chat.py` (blends prior user turn into the retrieval query only for short/reference follow-ups, keeping the LLM prompt focused on the current question; zero extra LLM calls, `0 MB` RAM), (3) Honest counting rule `#11` in `app/services/prompt_builder.py` (prohibits claiming whole-document/section total counts unless the full numbered list appears in `<evidence>`), and (4) bumped `RETRIEVAL_TOP_K` from `4` → `5` in `.env` (confirmed SQLite `app_settings` has no override). Added regression tests in `tests/test_bm25_retrieval.py`, `tests/test_answer_pipeline.py`, and `tests/test_context_and_prompt.py`. Verified `80 passed in 14.42s` and real 647-chunk BM25 probe (`"how to make side bar"` now surfaces `Unit-10_Streamlit_Notes.pdf` `st.sidebar` p.1 rank #2 & p.2 rank #5).
- **2026-12-26 — Dual-Provider Chat Model Selector (Local Ollama Default + Optional Groq Cloud):** Added zero-new-dependency `app/services/groq_client.py` (`GroqClient`, `GROQ_ALLOWED_MODELS`: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, tailored `reasoning_effort="low"` / `reasoning_format="parsed"`, `<think>` stripping, `OllamaMetrics` mapping, strict secret hygiene). Extended `app/config.py`, `.env.example`, `.env` (`GROQ_API_KEY` empty placeholder), `app/schemas.py` (`provider`/`model` on `ChatAskRequest`, `provider` on `GenerationSummary`, `ChatProviderOption` + `providers` on `ChatHealthResponse`), `app/services/answer_pipeline.py` (polymorphic `llm_client`, semaphore strictly for local Ollama), and `app/api/chat.py` (allowlisted routing + `429`/`502`/`503`/`504` mapping + zero-secret health). Updated `frontend/src/pages/ChatPage.jsx` with a compact Local/Cloud model dropdown, `"Cloud · Excerpts sent to Groq"` privacy badge, per-message provider/model badge, and safe `localStorage` selection. Added `tests/test_groq_client.py` (mocked). Verified `83 passed in 20.55s` and clean Vite build.
- **2026-12-26 — Live Local vs. Groq Benchmark & Final 2-Option Selector (`qwen3:1.7b` + `qwen/qwen3.8-27b`):** Moved user's `GROQ_API_KEY` safely from tracked `.env.example` into git-ignored `.env` (cleared `.env.example`). Ran live 6-question head-to-head benchmark across real uploaded PDFs (`PB_Python-I_SEM III_2025.pdf` & `Unit-10_Streamlit_Notes.pdf`): Groq ran `17×–63×` faster (`1.21–1.63 s` vs `22.3–91.4 s` CPU), and **`qwen/qwen3.8-27b`** was the clear best online model (`1.48 s`, exact ASCII `[S1][S2][S3]` citations on Q5). Per user request, narrowed `GROQ_ALLOWED_MODELS` and Chat UI dropdown to **exactly 2 options**: (1) `Local · qwen3:1.7b (Ollama)` (default/offline) and (2) `Cloud · Qwen 3.8 27B (Online · Best Accuracy) (Groq)`. Fixed two benchmark findings: added fullwidth bracket support `【S#】` in `app/services/citation_service.py` (and abstention stripping in `answer_pipeline.py`), and gave Groq an `8192`-token context window (`_GROQ_CONTEXT_WINDOW` via `context_window_override`) so relevant chunks are no longer dropped by Local's `2048` CPU cap. Verified `83 passed in 21.10s`.
- **2026-12-27 — Phase 1–7 Forensic Loop Audit, Contextual Chunking, Deduplication & Qwen3 Restore:** Traced failing query `"give me about example 6 in part 2"` across all 7 phases (`chunk_0010` ranked BM25 `#86` / Dense `#504`; `PB_Python` had `350` duplicate `table` + `267` `text` chunks = `617`; Python comment `# Expander` poisoned `section_heading` across pages 2–5). Fixed in: (1) `app/services/chunker.py` — ignores Python `# comment`/separator lines (peeking at neighboring & next blocks), detects 2-level hierarchy (`Part/Unit/Chapter N:` + `Example/Exercise/Problem N:`) even on single newlines, prepends `[Document: ... | Part > Example]` contextual header, strips document-level repeated boilerplate lines, and skips duplicate `table` chunks when `>= 75%` of table tokens already appear in page prose; (2) `app/services/bm25_retriever.py` — query-side `_QUERY_STOPWORDS` + `_EXACT_BIGRAM_BONUS = 12.0` for consecutive query bigrams; (3) `.env` — restored `Qwen/Qwen3-Embedding-0.6B` (`pagesage_documents`, `1024`-dim, `EMBEDDING_MAX_LENGTH=512`, `BATCH_SIZE=8`, `CHUNK=350/50/450` after loop caught `1468 > 1024` code chunk truncation); (4) `app/api/chat.py` — tuned `_GROQ_CONTEXT_WINDOW=4096` for Groq's `7,000` ITPM free tier; (5) deleted `18` orphan Chroma vectors (`doc_0fee5148c42c`) so SQLite, ChromaDB, and BM25 are **100% consistent (`169 == 169 == 169`)**. Re-indexed both PDFs (`Unit-10`: `21` chunks, `PB_Python`: `148` chunks, down from `647` → `169`!). Added unit tests in `tests/test_chunker.py` & `tests/test_bm25_retrieval.py`. Verified **`85 passed in 14.20s`** and full live loop tests (`Example 6 in Part 2` nailed on **both** `qwen/qwen3.8-27b` `[S3] p.4` in `1.33s` gen and local `qwen3:1.7b`; `Example 2` nailed `"Parth Sinroza"`/`Department`/`1:2` `[S2] p.2` in `1.73s`; `sidebar` nailed `2.02s`; `MCQ count` obeyed Rule `#11` `1.71s`; out-of-syllabus abstained `1.48s`). Documented remaining known limit: bare row-ID lookup (`sr.no. 20`) inside 60 repeated-header table pages.
- **2026-12-27 — Visual Recruiter-Ready & Interview-Prep `README.md`:** Rewrote `README.md` with badges, 2 Mermaid diagrams (full architecture + dual-provider privacy sequence), complete active + benchmarked model inventory, exact `eval_data/` & live benchmark tables, verified folder structure, complete API reference, database separation table, security controls, setup commands, 10 real-project interview Q&As, and honest known limitations.
