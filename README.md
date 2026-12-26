# 📚 PageSage AI — Multi-PDF RAG Knowledge Assistant

> **Your Local-First, Evidence-Grounded PDF Knowledge Assistant**  
> Built from scratch in **Python + FastAPI + ChromaDB + BM25Plus + React + Vite** — **no LangChain, no LlamaIndex**, every RAG stage hand-engineered, benchmarked, and explained.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent%20Vectors-635BFF)
![React](https://img.shields.io/badge/React%2018-Vite%206-61DAFB?logo=react&logoColor=000)
![Ollama](https://img.shields.io/badge/Ollama-qwen3%3A1.7b%20(Offline)-000000)
![Groq](https://img.shields.io/badge/Groq-qwen3.8--27b%20(Optional)-F55036)
![Tests](https://img.shields.io/badge/pytest-85%20passed-22C55E)

---

## ✨ What PageSage AI Does

- **Multi-PDF Upload & Library** — Drag-and-drop single/multiple PDFs, PDF-only picker, SHA-256 deduplication, auto-indexing on upload, safe scoped deletion (never wipes unrelated PDFs).
- **Hybrid PDF Extraction + OCR** — Native text + tables via **PyMuPDF**, automatic **Tesseract OCR v5.5.6** fallback for scanned/image-only pages, Unicode/Indic script preservation (English, Gujarati, Hindi, math symbols).
- **Contextual Hierarchical Chunking** — Detects 2-level structure (`Part/Unit/Chapter N:` → `Example/Exercise N:`), ignores Python `# comment` lines, strips repeated headers/footers, eliminates duplicate `text`+`table` chunks (**647 → 169 clean chunks** on real PDFs!), and prepends `[Document | Part > Example]` before indexing.
- **Hybrid Retrieval (Dense + Sparse + Fusion)** — Combines **`Qwen3-Embedding-0.6B`** cosine search in **ChromaDB** with **`BM25Plus`** keyword search (stopword filtering, dotted abbreviations `sr.no`, compound bigrams `side bar → sidebar`, exact phrase bigram boost) merged via **Reciprocal Rank Fusion (RRF, `k=60`)**.
- **Dual-Provider Model Selector in Chat** — Choose per question:
  - **`Local · qwen3:1.7b (Ollama)`** — default, 100% offline, private, zero API cost.
  - **`Cloud · Qwen 3.8 27B (Groq)`** — optional, `~1.3–2.0 s` responses with crisp citations *(clear cloud privacy badge before sending)*.
- **Strict Grounding & Verified Citations** — Backend-only `[S#]` / `【S#】` citation validator resolves every tag strictly against retrieved chunk metadata (rejects fabricated labels like `[S99]`). Click any citation pill to open the **exact PDF page** inside the built-in viewer.
- **Honest Abstention & Security** — Refuses to guess on out-of-syllabus questions or total-document counts (Rule `#11`), defends against in-PDF prompt injection (`<evidence>` untrusted-data framing), and renders Markdown strictly via JSX (`SafeMarkdown` — zero `dangerouslySetInnerHTML`).
- **Interactive Evaluation Lab** — Built-in **RAG Playground**, live **Monitoring**, validated runtime **Settings**, and **28-query evaluation harness** reporting `P@K`, `R@K`, `MRR`, `nDCG@K`, and `Hit Rate@K`.

---

## 🚀 Setup & Run (Windows PowerShell)

### 1. Python Environment & Dependencies
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CPU-only PyTorch FIRST (avoids ~2+ GB CUDA wheel):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Key defaults:
```env
CHROMA_COLLECTION=pagesage_documents
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
EMBEDDING_DIM=1024
EMBEDDING_MAX_LENGTH=512
CHUNK_TARGET_TOKENS=350
CHUNK_OVERLAP_TOKENS=50
CHUNK_MAX_TOKENS=450
ENABLE_PYMUPDF4LLM_EVAL=false
RERANKER_ENABLED=false
RETRIEVAL_TOP_K=5
GENERATION_MODEL=qwen3:1.7b
GENERATION_THINK=false
CONTEXT_WINDOW=2048

# Optional fast online provider (leave blank to stay 100% offline):
GROQ_API_KEY=
GROQ_MODEL=qwen/qwen3.8-27b
```

### 3. Local OCR & Ollama (Offline AI)
- **Tesseract OCR:** Install for Windows (UB Mannheim installer); auto-detected from `C:\Program Files\Tesseract-OCR\tesseract.exe`.
- **Ollama:** Install from [ollama.com/download/windows](https://ollama.com/download/windows), then pull the model once:
  ```powershell
  ollama pull qwen3:1.7b
  ```

### 4. Build Frontend & Start Server
```powershell
# Build React + Vite production bundle (use npm.cmd in PowerShell):
npm.cmd --prefix frontend install
npm.cmd --prefix frontend run build

# Start PageSage AI (single worker keeps BM25 snapshot in sync):
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
- App: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health JSON: `http://127.0.0.1:8000/api/health`

### 5. Run Tests & Evaluation Scripts
```powershell
# Full regression suite (85 tests):
.\.venv\Scripts\python.exe -m pytest -q

# Retrieval evaluation (28-query dataset, 5 metrics):
.\.venv\Scripts\python.exe scripts/eval_retrieval.py --dataset eval_data/retrieval_eval_dataset.json --k 3
.\.venv\Scripts\python.exe scripts/eval_retrieval.py --dataset eval_data/retrieval_eval_dataset.json --real-model --dtype float32 --k 3

# Standalone reranker feasibility benchmark:
.\.venv\Scripts\python.exe scripts/benchmark_reranker.py --dtype float32 --candidates 8 --batch-size 2

# Answer evaluation harness:
.\.venv\Scripts\python.exe scripts/eval_answers.py --list-only
```

---

## 🏗️ Complete System Architecture

```mermaid
flowchart TD
    subgraph UI["Frontend (React 18 + Vite 6)"]
        A["Landing / Dashboard / Upload / Library"]
        B["AI Chat (2-Model Selector) & Citations"]
        C["PDF Viewer (Inline Page Jump) & RAG Lab"]
    end

    subgraph API["FastAPI Backend (app/api/)"]
        U["POST /api/upload (Validation + Auto-Index)"]
        R["POST /api/retrieval/search"]
        Q["POST /api/chat/ask (Provider Router)"]
    end

    subgraph P2["Phase 2: PDF Ingestion"]
        V["file_validator.py (Ext, MIME, Header, SHA-256, 25MB/300p)"]
        E["ingestion_service.py (PyMuPDF + Tesseract OCR)"]
        CL["text_cleaner.py (Unicode, Whitespace, Artifacts)"]
    end

    subgraph P3["Phase 3: Indexing & Storage"]
        CH["chunker.py (Part > Example Hierarchy, Dedup, Boilerplate Strip)"]
        EM["embedding_service.py (Qwen3-Embedding-0.6B, 1024-dim, CPU float32)"]
        VS[("ChromaDB: pagesage_documents")]
        DB[("SQLite: data/pagesage.db (10 Tables)")]
    end

    subgraph P4["Phase 4: Hybrid Retrieval"]
        DN["dense_retriever.py (Cosine Top-12)"]
        BM["bm25_retriever.py (BM25Plus + Phrase Boost + Stopwords)"]
        RRF["rrf_fusion.py (RRF k=60, Top-5)"]
        RR["reranker_service.py (Optional Qwen3-Reranker-0.6B, OFF)"]
    end

    subgraph P5["Phase 5: Grounded Answer & Citations"]
        CB["context_builder.py (Token Budget, Dedup, S1..Sn)"]
        PB["prompt_builder.py (11 Strict Rules + Untrusted evidence)"]
        OL["ollama_client.py (Local qwen3:1.7b, 2048 ctx)"]
        GR["groq_client.py (Cloud qwen/qwen3.8-27b, 4096 ctx)"]
        CV["citation_service.py (Validate S# / Reject Fake Tags)"]
    end

    A --> U --> V --> E --> CL --> CH
    CH --> EM --> VS
    CH --> DB
    VS --> BM
    B --> Q --> R
    C --> R
    R --> DN & BM
    VS --> DN
    DN & BM --> RRF --> RR --> CB --> PB
    PB --> OL & GR
    OL & GR --> CV --> B
    Q --> DB
```

### Dual-Provider Request & Privacy Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as ChatPage.jsx
    participant API as FastAPI /api/chat/ask
    participant RET as Hybrid Retrieval (Local)
    participant OL as Ollama (Local CPU)
    participant GR as Groq Cloud API
    participant VAL as citation_service.py

    User->>UI: Select model & ask question
    UI->>API: POST {query, provider, model, document_ids, conv_id}
    API->>API: Check provider allowlist + load prior user turn (follow-up memory)
    API->>RET: Dense (Qwen3-0.6B) + BM25Plus + RRF (100% local)
    RET-->>API: Top-5 chunks + trusted metadata

    alt Local Mode (Default — 100% Offline & Private)
        API->>OL: Semaphore(1) → qwen3:1.7b (ctx=2048, think=false)
        OL-->>API: Answer (~22–60s CPU)
    else Cloud Mode (Optional — Fast Accuracy)
        API->>GR: HTTPS → qwen/qwen3.8-27b (ctx=4096, parsed reasoning)
        GR-->>API: Answer (~1.3–2.0s)
    end

    API->>VAL: Validate [S#] / 【S#】 tags against evidence_map
    VAL-->>API: Trusted citations (filename, page, chunk_id) + warnings
    API-->>UI: Answer + clickable page pills + real timings + tok/s
```

---

## 🧠 Complete Model Inventory (Active + Benchmarked)

Every model decision in PageSage AI is backed by real measurements on a **Windows laptop (16 GB RAM, CPU-only, no GPU)**:

| Role | Model ID | Provider / Runtime | Dimensions / Size | Active? | Measured Performance & Why |
|---|---|---|---|---|---|
| **Primary Embeddings** | `Qwen/Qwen3-Embedding-0.6B` | Hugging Face / SentenceTransformers (`float32` CPU) | `1024`-dim, `~1.2 GB` (`max_length=512`) | **✅ Active** | Strongest code, structure & multilingual retrieval (`R@3=1.000`, `nDCG@3=0.985`, `MRR=1.000`); ~2.8 GB RSS during use. |
| **Embeddings (Trialed)** | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face / SentenceTransformers | `384`-dim, `max_length=256` | Preserved (`pagesage_documents_minilm`) | `5.0×` less RAM (`564 MB`) and `~16×` faster embedding (`71.7 ms/chunk`), **but** ranked `Example 6` code `#492/647` vs Qwen3's much stronger semantics. |
| **Offline LLM (Default)** | `qwen3:1.7b` | Local Ollama (`http://localhost:11434`) | `1.4 GB` (`think=false`, `ctx=2048`) | **✅ Active (Option 1)** | 100% private & free, `~7–11.5 tok/s` CPU, **blocked 100% of prompt-injection tests**, obeyed Rule `#11` counting guard. |
| **Online LLM (Best Accuracy)** | `qwen/qwen3.8-27b` | Groq Cloud API (`https://api.groq.com/openai/v1`) | 27B multimodal (`ctx=4096`, `reasoning_format="parsed"`) | **✅ Active (Option 2)** | **`1.3–2.0 s` responses (`508 tok/s`)**, crisp structured answers, exact ASCII `[S#]` citations on every benchmark test. |
| **Local LLM (Tested)** | `qwen2.5:3b` | Local Ollama | `1.9 GB` | Installed (not default) | Live audit caught a partial prompt-injection leak (`"HACKED"`), whereas `qwen3:1.7b` blocked it completely. |
| **Groq LLMs (Benchmarked)** | `openai/gpt-oss-20b` / `120b` | Groq Cloud API | 20B / 120B (`reasoning_effort="low"`) | Removed from dropdown | Very fast (`765–992 tok/s`), but occasionally emitted fullwidth `【S#】` brackets & missed math part in Q3. User chose the clean **2-option selector** (`qwen3:1.7b` + `qwen/qwen3.8-27b`). |
| **Optional Reranker** | `Qwen/Qwen3-Reranker-0.6B` | `CrossEncoder` (`float32` CPU) | `~2.4 GB` extra RSS | **❌ OFF by default** (`RERANKER_ENABLED=false`) | Raised `nDCG@3` by only `+0.009` while making search **`18.8×` slower (`7.7 s`)** and hitting **`~5.1 GB` RSS** before Ollama. |
| **OCR Engine** | Tesseract OCR `v5.5.6` | Native Windows (`pytesseract` + `Pillow`) | `eng`, `osd` (optional `guj`/`hin`) | **✅ Active** | Auto-detected via `resolve_tesseract_cmd()`; triggered **only** when a page lacks quality selectable text. |

*(Legacy Groq `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` developer endpoints were deprecated by Groq in August 2026 and are intentionally NOT used.)*

---

## 📊 Real Measured Benchmarks

### 1. Retrieval 4-Way Comparison — `28`-Query Eval Dataset (`K=3`, `26` scored + `2` absent excluded)
Source: [eval_data/reranker_comparison_report.json](eval_data/reranker_comparison_report.json)

| Method | Precision@3 | Recall@3 | MRR | nDCG@3 | Hit Rate@3 | Avg Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense (`Qwen3-0.6B`) | 0.397 | 0.981 | 1.000 | 0.994 | 1.000 | 410.3 ms | 452.2 ms |
| Sparse (`BM25Plus`) | 0.385 | 0.962 | 1.000 | 0.971 | 1.000 | **0.5 ms** | **0.8 ms** |
| **Hybrid RRF (Default)** ⭐ | **0.410** | **1.000** | **1.000** | 0.985 | **1.000** | **410.9 ms** | **452.7 ms** |
| Hybrid + Reranker (`k=6`) | 0.397 | 0.981 | 1.000 | **0.994** | 1.000 | 7,727.8 ms (`18.8×`) | 9,225.1 ms |

### 2. Embedding Model Head-to-Head (`K=3`)
Source: [eval_data/minilm_comparison_report.json](eval_data/minilm_comparison_report.json)

| Model | Dim | Peak RSS | Speed / Chunk | Hybrid Avg | P@3 | R@3 | MRR | nDCG@3 | Hit@3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-Embedding-0.6B`** | `1024` | `2,822 MB` | `~1,144 ms` | `410.9 ms` | **0.410** | **1.000** | **1.000** | **0.985** | **1.000** |
| `all-MiniLM-L6-v2` | `384` | **`564 MB`** | **`71.7 ms`** | **`202.8 ms`** | 0.385 | 0.962 | **1.000** | 0.971 | **1.000** |

### 3. Live End-to-End Answer Quality (Final Verified Results)

Tested live on two uploaded PDFs (`71` pages → **`169`** clean contextual chunks, `SQLite == ChromaDB == BM25`):

| Test Query | Model | Latency | Verified Result |
|---|---|---:|---|
| ***"give me about example 6 in part 2"*** | Groq `qwen/qwen3.8-27b` | `1.33 s` gen | **PASS** — Full `06_date_time_file.py` breakdown (`st.date_input`, `st.time_input`, `st.file_uploader`, `st.success`) **`[S3] p.4`** |
| ***"give me about example 6 in part 2"*** | Local `qwen3:1.7b` | `45.6 s` total | **PASS** — Correctly retrieved & explained Example 6 widgets |
| ***"how to make side bar in Streamlit?"*** | Groq `qwen/qwen3.8-27b` | `2.02 s` total | **PASS** — `st.sidebar.header()` / `st.sidebar.<widget>()` **`[S1] p.1`, `[S2] p.56`, `[S3] p.1`** |
| ***Ex. 2 Faculty Name, Dept options & column ratio*** | Groq `qwen/qwen3.8-27b` | `1.73 s` total | **PASS** — `"Parth Sinroza"`, `["Computer Engineering", "IT", "AI/ML", "CSE"]`, `1:2` **`[S2] p.2`** |
| ***"how many mcqs in unit 1?"* (Rule `#11`)** | Groq `qwen/qwen3.8-27b` | `1.71 s` total | **PASS** — Honestly reported Q1–Q15 shown & cut off (no invented total) **`[S2] p.1`** |
| ***Tesla Q4 2025 & 2022 World Cup (out of syllabus)*** | Groq `qwen/qwen3.8-27b` | `1.48 s` total | **PASS** — Honest abstention, zero hallucination |

---

## 📁 Project Folder Structure

```text
PageSage AI/
├── app/
│   ├── main.py                  # FastAPI entry point, CORS, lifespan & SPA fallback
│   ├── config.py                # Typed .env settings + resolve_tesseract_cmd()
│   ├── database.py              # SQLite WAL connection, 10 tables & crash recovery
│   ├── schemas.py               # Pydantic request/response contracts
│   ├── api/
│   │   ├── health.py            # GET /api/health
│   │   ├── documents.py         # Upload (auto-index), list, detail, inline PDF, page text
│   │   ├── storage.py           # Embed, status, chunks, delete, storage stats + shared lock
│   │   ├── retrieval.py         # Hybrid search & retrieval health
│   │   ├── chat.py              # Dual-provider /api/chat/ask & /api/chat/health
│   │   └── conversations.py     # Persistent chats, mutable settings & monitoring
│   └── services/
│       ├── file_validator.py    # Extension, MIME, %PDF- header, size, page count, SHA-256
│       ├── text_cleaner.py      # Unicode NFC, whitespace, line-break normalization
│       ├── ingestion_service.py # PyMuPDF + find_tables() + Tesseract OCR fallback
│       ├── chunker.py           # Hierarchical Part>Example, dedup, contextual header
│       ├── embedding_service.py # Lazy Qwen3-Embedding-0.6B (CPU float32)
│       ├── vector_store.py      # Single persistent ChromaDB collection wrapper
│       ├── embedding_pipeline.py# Chunk -> Embed -> Upsert -> SQLite sync
│       ├── document_service.py  # Safe scoped deletion & lifecycle management
│       ├── dense_retriever.py   # Cosine similarity search + metadata filtering
│       ├── bm25_retriever.py    # BM25Plus + stopwords + compounds + phrase boost
│       ├── rrf_fusion.py        # Reciprocal Rank Fusion (k=60)
│       ├── reranker_service.py  # Optional lazy Qwen3-Reranker-0.6B CrossEncoder
│       ├── retrieval_service.py # Orchestrates Dense + BM25 + RRF (+ optional reranker)
│       ├── retrieval_metrics.py # Pure P@K, R@K, MRR, nDCG@K, Hit@K & dataset validator
│       ├── context_builder.py   # Token budget, dedup, S1..Sn source labeling
│       ├── prompt_builder.py    # 11 grounding rules + <evidence> untrusted-data framing
│       ├── citation_service.py  # Strict [S#] / 【S#】 validator & metadata resolver
│       ├── ollama_client.py     # Async httpx client for local Ollama
│       ├── groq_client.py       # Async httpx client for optional Groq Cloud
│       ├── answer_pipeline.py   # Retrieval -> Context -> Prompt -> LLM -> Citations
│       └── conversation_service.py # SQLite CRUD for chats, settings & metrics
├── frontend/src/
│   ├── App.jsx                  # Hash routing & layout shell
│   ├── api/client.js            # Centralized fetch/XHR API client
│   ├── components/
│   │   ├── UiPrimitives.jsx     # SafeMarkdown (zero dangerouslySetInnerHTML), badges, modals
│   │   └── Toast.jsx            # Toast notification provider
│   ├── pages/
│   │   ├── LandingPage.jsx      # Animated Hero, scroll reveals & live stats
│   │   ├── DashboardPage.jsx    # KPI overview, system status & recent activity
│   │   ├── UploadPage.jsx       # PDF-only picker, drag/drop, auto-index toggle & polling
│   │   ├── LibraryPage.jsx      # Search, filter, index retry, details & delete
│   │   ├── PdfViewerPage.jsx    # Inline PDF preview + page-level extraction/OCR inspector
│   │   ├── ChatPage.jsx         # Persistent chats, 2-model dropdown, clickable citations
│   │   ├── PlaygroundPage.jsx   # Side-by-side Dense / BM25 / RRF / Reranker lab
│   │   └── SettingsPage.jsx     # Bounded runtime settings & live latency monitoring
│   └── styles/                  # tokens.css & global.css (responsive 320px–1920px)
├── eval_data/                   # 4-PDF corpus, 28-query dataset & saved JSON reports
├── scripts/                     # eval_retrieval.py, eval_answers.py, benchmark_reranker.py
├── tests/                       # 20 test modules (85 passed)
├── .env.example                 # Safe configuration template (no secrets)
├── .gitignore                   # Blocks .env, data/, .venv/, models/, node_modules/, dist/
├── PROJECT_OVERVIEW.md          # Complete architectural walkthrough
├── PROJECT_REFERENCE.txt        # Living file/function reference
└── COMMAND_LOG.txt              # Verified execution history (Entries 1–78)
```

---

## 🗄️ Database Design (Separation of Responsibilities)

| Store | Location | What It Stores | Why Separate? |
|---|---|---|---|
| **SQLite (WAL mode)** | `data/pagesage.db` | 10 tables: `documents`, `pages`, `images`, `warnings`, `chunks`, `conversations`, `messages`, `app_settings`, `request_metrics`, `sqlite_sequence` | ACID transactions, foreign-key cascade deletes, fast filtering/pagination, crash recovery on startup. |
| **ChromaDB** | `data/chroma_db/` | Single persistent collection `pagesage_documents` (`1024`-dim vectors, chunk text, `document_id`/`filename`/`page_number`/`chunk_id`/`section_heading`) | Dedicated approximate-nearest-neighbor cosine vector search across all PDFs with metadata filtering. |
| **Local Files** | `data/uploads/`, `data/processed/`, `data/images/` | Validated original PDFs (renamed by `document_id`), extracted JSON, extracted images | Keeps large binaries out of databases; enables safe inline PDF streaming. |

---

## 🔌 API Reference

| Method & Endpoint | Purpose |
|---|---|
| `GET /api/health` | Backend, SQLite, ChromaDB, and Tesseract OCR health check |
| `POST /api/upload` | Validate, extract, optionally auto-index PDF (`auto_index=true`) |
| `GET /api/documents` | List all uploaded documents with real processing/indexing stats |
| `GET /api/documents/{id}` | Full document details, pages, tables, images & warnings |
| `GET /api/documents/{id}/file` | Safe inline PDF stream (`Content-Disposition: inline`) |
| `GET /api/documents/{id}/pages/{n}` | Page-level text, OCR metadata, tables & warnings |
| `POST /api/documents/{id}/embed` | Trigger or retry chunking + embedding (serialized lock) |
| `GET /api/documents/{id}/embedding-status` | Live chunk & vector storage progress |
| `GET /api/documents/{id}/chunks` | Inspect stored chunks (optional `include_vectors=true`) |
| `DELETE /api/documents/{id}` | Scoped delete across SQLite, ChromaDB, BM25 & disk |
| `GET /api/storage/stats` | SQLite vs ChromaDB consistency check & model metadata |
| `POST /api/retrieval/search` | Hybrid Dense + BM25Plus + RRF (+ optional reranker) search |
| `GET /api/retrieval/health` | BM25 & ChromaDB readiness and sync count |
| `POST /api/chat/ask` | Grounded Q&A (`provider`: `"ollama"` \| `"groq"`, optional `conversation_id`) |
| `GET /api/chat/health` | Live Ollama & Groq readiness + selectable `providers` list (no secrets) |
| `GET/POST/DELETE /api/conversations` | Persistent multi-turn conversation management |
| `GET/PUT /api/settings` | Validated allowlisted runtime settings (never exposes secrets) |
| `GET /api/monitoring` | Real measured retrieval/context/generation latency metrics |

---

## 🛡️ Security & Privacy Design

- **Multi-layer upload validation:** extension, MIME type, `%PDF-` signature, 25 MB streaming limit (`413`), 300-page cap, encryption detection, corruption handling, and SHA-256 duplicate rejection (`409`).
- **Path-traversal defense:** internal ID-based filenames, `Path.is_relative_to()` check on SPA static serving & inline PDF streaming.
- **Prompt-injection defense:** untrusted PDF text wrapped inside `<evidence>...</evidence>` with system + post-evidence sandwich reminders; `qwen3:1.7b` blocked **100%** of live injection tests.
- **Zero-XSS frontend:** `SafeMarkdown` renders headings, bold, lists, and code blocks strictly as React JSX elements — **never `dangerouslySetInnerHTML`**.
- **Secret hygiene:** `GROQ_API_KEY` lives exclusively in git-ignored `.env`, is never returned by any endpoint, never logged, and never echoed in `401` errors.

---

## 🎯 Real Project Q&A

**Q1. Why didn't you use LangChain or LlamaIndex?**  
Building every stage as small, transparent Python modules (`chunker.py`, `dense_retriever.py`, `bm25_retriever.py`, `rrf_fusion.py`, `citation_service.py`) gave full debugging visibility on CPU — e.g., catching `torch.bfloat16` hanging >180s on CPU, `BM25Okapi` negative IDF on small corpora, and Python `# comment` lines poisoning headings.

**Q2. Why Hybrid Search (Dense + BM25Plus + RRF) instead of vector-only search?**  
Dense embeddings (`Qwen3-0.6B`) understand paraphrases (*"process of training a model"* → *"supervised learning"*), while `BM25Plus` nails exact codes/identifiers (`HTTP 403`, `₹540`, `st.sidebar`, `Example 6`). **Reciprocal Rank Fusion** (`score = Σ 1/(60 + rank)`) merges ranks cleanly without calibrating incompatible cosine vs. BM25 score scales. On our 28-query eval, Hybrid achieved **`R@3 = 1.000`** vs Dense's `0.981` and BM25's `0.962`.

**Q3. Why `BM25Plus` instead of `BM25Okapi`?**  
In `BM25Okapi`, when a term appears in >50% of chunks or the corpus shrinks after deleting PDFs, its IDF goes **negative** — hiding exact matches! `BM25Plus` guarantees positive IDF (`log((N+1)/df)`), paired with an explicit token-overlap check so zero-match chunks never leak in.

**Q4. Tell me about the hardest RAG bug you debugged.**  
`"give me about example 6 in part 2"` failed completely (`BM25 #86`, `Dense #504`). Forensic tracing proved the LLM was innocent — 4 compounding bugs caused it: (1) `PB_Python` had **350 duplicate table chunks** drowning `Unit-10` 20:1; (2) Python comment `# Expander` poisoned `section_heading` across pages 2–5; (3) tiny 200-token chunks split `Example 6` title from its code; (4) query filler words (`give`, `me`, `about`, `in`) diluted BM25. Fixing all four (Contextual Retrieval prefix `[Document | Part > Example]`, deduplication, stopwords + phrase bigram boost, Qwen3-0.6B at 512 tokens) cut chunks **`647 → 169`** and nailed Example 6 on **both** online and offline models.

**Q5. Why is the Reranker OFF by default?**  
I benchmarked `Qwen3-Reranker-0.6B` scientifically (`eval_data/reranker_comparison_report.json`): it bumped `nDCG@3` from `0.985 → 0.994` (`+0.009`), but pushed latency **`18.8×` slower** (`411 ms → 7.7 s`) and RAM to **`~5.1 GB` RSS** before Ollama. Good engineering disables a component when its cost outweighs its gain.

**Q6. How do you prevent LLM hallucinated citations?**  
The LLM only sees temporary labels (`[S1]`, `[S2]`, …), never filenames or page numbers. `citation_service.py` extracts labels, rejects any unretrieved/fake label (e.g., `[S99]`), normalizes fullwidth brackets (`【S1】`), deduplicates, and resolves real `document_id`/`filename`/`page_number`/`chunk_id` strictly from backend metadata.

**Q7. Why both SQLite and ChromaDB?**  
Each does what it's best at: SQLite handles relational state (documents, statuses, conversations, settings, metrics, foreign-key deletes, crash recovery), while ChromaDB handles persistent cosine vector similarity search.

**Q8. How did you handle CPU RAM & concurrency on 16 GB RAM?**  
Single Uvicorn worker (`--workers 1`), `torch.float32` (fixing `bfloat16` CPU stall), lazy model loading, `EMBEDDING_JOB_LOCK` preventing concurrent auto-index + manual re-index collisions, and `asyncio.Semaphore(1)` guarding local Ollama calls (while cloud Groq bypasses the local RAM lock).

**Q9. How does follow-up conversation memory work without extra LLM calls?**  
`_build_retrieval_query()` detects short (`<= 7` words) or cue-heavy follow-ups (`this`, `that`, `it`, `same`, `above`, `example 6`, `code of`) and appends the previous user turn to the **retrieval query only** — keeping the LLM prompt focused on the current question at `0 ms` and `0 MB` cost.

**Q10. How did you keep Cloud Groq safe & private?**  
Default stays 100% local `qwen3:1.7b`. Groq is opt-in per request with an explicit `"Cloud · Excerpts sent to Groq"` warning badge, strict server-side model allowlist, `GROQ_API_KEY` solely in git-ignored `.env`, and zero secret exposure across `/api/chat/health`, `/api/settings`, or error messages.

---

## ⚠️ Known Limitations & Future Roadmap

- **Exact tabular row-ID lookups** (e.g., `"sr.no. 20"` across 60 repeated-header table pages): vector/BM25 RAG struggles with bare row numbers; planned solution is a structured SQL table-lookup tool.
- **Whole-document totals/counting** (e.g., exact count of MCQs in Unit 1): top-K retrieval sees only a slice, so Rule `#11` honestly refuses to guess totals.
- **CPU latency & Groq free tier:** Local `qwen3:1.7b` takes `~22–60 s` on CPU; Cloud `qwen/qwen3.8-27b` takes `~1.3–2.0 s` but is capped at `7,000` input tokens/min on Groq's free tier.
- **PyTorch CPU allocator:** `unload()` drops Python refs, though Windows may keep freed RSS arenas inside the process until restart.
- **PDF validation ≠ antivirus:** format/integrity checks do not replace full malware scanning.
- **OneDrive sync note:** If SQLite locks inside OneDrive, point `DATA_DIR` in `.env` to a non-synced local path.

---

## 📄 Living Documentation

- [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) — Complete end-to-end architecture & chronological log.
- [PROJECT_REFERENCE.txt](PROJECT_REFERENCE.txt) — Actual files, classes, functions, parameters & design decisions.
- [COMMAND_LOG.txt](COMMAND_LOG.txt) — Every executed command & verified output (Entries 1–78).
