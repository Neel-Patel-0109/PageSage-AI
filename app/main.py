"""
Purpose: Main FastAPI entry point for PageSage AI.

Wires together:
- Application startup/shutdown lifecycle (directories, SQLite schema, job recovery)
- Safe global exception handling (never leaks tracebacks or file paths)
- API routers (`health`, and `documents` in Step 9)
- Static frontend serving (`static/index.html`, CSS, JS)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.retrieval import router as retrieval_router
from app.api.retrieval import safe_refresh_bm25
from app.api.storage import router as storage_router
from app.config import ensure_directories, settings
from app.database import init_db, recover_interrupted_jobs

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pagesage")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize local storage and SQLite tables when the server starts."""
    ensure_directories(settings)
    init_db(settings.db_path)
    recovered = recover_interrupted_jobs(settings.db_path)
    if recovered > 0:
        logger.warning("Recovered %d interrupted processing job(s) on startup.", recovered)
    # Rebuild in-memory BM25 index from persistent ChromaDB for completed docs
    safe_refresh_bm25()
    logger.info("%s started (host=%s, port=%s).", settings.app_name, settings.app_host, settings.app_port)
    yield
    logger.info("%s shutting down.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description="Local CPU-first PDF Knowledge Assistant (Phase 7: Integrated React + Vite App).",
    version="0.7.0",
    lifespan=lifespan,
)

# Allow local Vite dev server only (production build is served same-origin by FastAPI)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch unexpected errors globally so clients get a safe JSON message
    instead of internal Python tracebacks or Windows filesystem paths.
    """
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "An unexpected server error occurred. Please check server logs.",
        },
    )


# Register API routes
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(storage_router)
app.include_router(retrieval_router)
app.include_router(chat_router)
app.include_router(conversations_router)

# Serve built React + Vite frontend (`frontend/dist`) and keep `/static` safe
_assets_dir = settings.frontend_dist_dir / "assets"
if _assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")
if settings.frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the built React + Vite SPA entry HTML."""
    index_file = settings.frontend_dist_dir / "index.html"
    if not index_file.is_file():
        index_file = settings.frontend_dir / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend build not found. Run npm run build in frontend/.")
    return FileResponse(str(index_file))


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa_fallback(full_path: str) -> FileResponse:
    """Serve static files inside frontend/dist or fall back to index.html for SPA routes."""
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    dist_dir = settings.frontend_dist_dir.resolve()
    candidate = (dist_dir / full_path).resolve()
    if candidate.is_relative_to(dist_dir) and candidate.is_file():
        return FileResponse(str(candidate))
    index_file = dist_dir / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Resource not found.")
