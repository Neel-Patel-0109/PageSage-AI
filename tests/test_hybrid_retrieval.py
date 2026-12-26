"""
Purpose: End-to-end integration and API tests for Phase 4 Hybrid Retrieval.

Covers:
1. MANDATORY 7-step multi-PDF lifecycle:
   Add PDF A -> Add PDF B -> Search ALL -> Search ONLY PDF B ->
   Delete PDF A -> Restart & rebuild BM25 -> Verify PDF B searchable & PDF A gone
   with exact filename, page_number, chunk_id, and document_id metadata.
2. Completed-only gate (incomplete/embedding/failed docs excluded from retrieval).
3. Honest degraded mode (BM25 failure -> `dense_only`, Dense failure -> `bm25_only`,
   both failing -> HTTP 503). NEVER labels single-branch results as `hybrid`.
4. FastAPI `POST /api/retrieval/search` & `GET /api/retrieval/health` (`200`, `400`, `404`, `503`).
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import httpx
import pytest

from app.api import retrieval as retrieval_api
from app.database import get_connection, init_db, utc_now_iso
from app.main import app
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.document_service import DocumentService
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService, RetrievalUnavailableError
from app.services.vector_store import VectorStore


class _SemanticFakeModel:
    """
    Deterministic fake encoder placing topics on orthogonal axes so we can test
    BOTH semantic paraphrase matching (Dense) and exact keyword matching (BM25).
    """

    def encode(self, texts: list[str], **_kwargs) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if any(w in low for w in ("label", "supervised", "predict", "train")):
                vec = [1.0, 0.0, 0.0, 0.0]
            elif any(w in low for w in ("oop", "inheritance", "class", "python")):
                vec = [0.0, 1.0, 0.0, 0.0]
            elif any(w in low for w in ("http", "403", "forbidden", "status")):
                vec = [0.0, 0.0, 1.0, 0.0]
            else:
                raw = [math.sin(len(text) + i) for i in range(4)]
                norm = math.sqrt(sum(v * v for v in raw)) or 1.0
                vec = [v / norm for v in raw]
            vectors.append(vec)
        return vectors


def _seed_doc(db_path: Path, doc_id: str, filename: str, file_hash: str, status: str = "extracted") -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, total_pages, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, filename, f"{doc_id}.pdf", file_hash, 512, 2, status, now, now),
        )


def _build_stack(tmp_path: Path):
    db_path = tmp_path / "pagesage.db"
    chroma_dir = tmp_path / "chroma_db"
    uploads = tmp_path / "uploads"
    processed = tmp_path / "processed"
    images = tmp_path / "images"
    for d in (uploads, processed, images):
        d.mkdir(parents=True, exist_ok=True)
    init_db(db_path)

    store = VectorStore(
        chroma_dir,
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=4,
        normalized=True,
    )
    emb = EmbeddingService(expected_dim=4, normalize=True, model_loader=_SemanticFakeModel)
    pipeline = EmbeddingPipeline(db_path=db_path, vector_store=store, embedding_service=emb)
    doc_service = DocumentService(db_path=db_path, vector_store=store)
    bm25 = BM25Retriever(batch_size=10)
    dense = DenseRetriever(embedding_service=emb, vector_store=store)
    retrieval = RetrievalService(db_path=db_path, dense_retriever=dense, bm25_retriever=bm25, rrf_k=60)
    return db_path, chroma_dir, uploads, processed, images, store, emb, pipeline, doc_service, bm25, dense, retrieval


def test_mandatory_7_step_multi_pdf_hybrid_integration(tmp_path: Path) -> None:
    db_path, chroma_dir, uploads, processed, images, store, emb, pipeline, doc_svc, bm25, _dense, retrieval = _build_stack(tmp_path)

    # Step 1: Process PDF A (Python Notes) + incomplete doc (must NOT appear!)
    _seed_doc(db_path, "doc_a", "Python_Notes.pdf", "hash_a")
    pipeline.process_document(
        {
            "document_id": "doc_a",
            "original_filename": "Python_Notes.pdf",
            "total_pages": 2,
            "pages": [
                {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Python inheritance allows classes to reuse methods."},
                {"page_number": 2, "extraction_method": "pymupdf", "cleaned_content": "HTTP 403 means Forbidden access denied."},
            ],
        }
    )
    _seed_doc(db_path, "doc_incomplete", "Half_Done.pdf", "hash_inc", status="embedding")
    retrieval.refresh_bm25_index()
    assert bm25.chunk_count == 2
    assert retrieval.search(query="HTTP 403 Forbidden").results[0].document_id == "doc_a"

    # Step 2: Process PDF B (Machine Learning) -> PDF A MUST remain!
    _seed_doc(db_path, "doc_b", "Machine_Learning.pdf", "hash_b")
    pipeline.process_document(
        {
            "document_id": "doc_b",
            "original_filename": "Machine_Learning.pdf",
            "total_pages": 2,
            "pages": [
                {"page_number": 8, "extraction_method": "pymupdf", "cleaned_content": "Supervised learning uses labelled training data."},
                {"page_number": 9, "extraction_method": "pymupdf", "cleaned_content": "Model accuracy is evaluated on held-out sets."},
            ],
        }
    )
    retrieval.refresh_bm25_index()
    assert bm25.chunk_count == 4

    # Step 3: Search ALL PDFs -> both A and B participate; incomplete doc excluded
    res_all = retrieval.search(query="How do machines predict from labels?", top_k=4)
    assert res_all.retrieval_mode == "hybrid"
    assert res_all.degraded is False
    assert res_all.result_counts.eligible_documents == 2
    assert res_all.results[0].document_id == "doc_b"
    assert res_all.results[0].page_number == 8
    assert res_all.results[0].rrf_score is not None
    assert "doc_incomplete" not in {r.document_id for r in res_all.results}

    # Step 4: Search ONLY PDF B -> zero chunks from PDF A
    res_b = retrieval.search(query="Python inheritance", document_ids=["doc_b"], top_k=4)
    assert all(r.document_id == "doc_b" for r in res_b.results)

    # Step 5: Delete PDF A safely -> removed from ChromaDB, SQLite, and BM25
    del_res = doc_svc.delete_document_safely("doc_a", uploads_dir=uploads, processed_dir=processed, images_dir=images)
    assert del_res.status == "deleted"
    retrieval.refresh_bm25_index()
    assert bm25.chunk_count == 2
    assert all(r.document_id == "doc_b" for r in retrieval.search(query="HTTP 403 Forbidden").results)

    # Step 6: Simulate restart & rebuild BM25 from persistent ChromaDB
    store.close()
    restarted_store = VectorStore(
        chroma_dir,
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=4,
        normalized=True,
    )
    restarted_bm25 = BM25Retriever()
    restarted_retrieval = RetrievalService(
        db_path=db_path,
        dense_retriever=DenseRetriever(embedding_service=emb, vector_store=restarted_store),
        bm25_retriever=restarted_bm25,
    )
    assert restarted_retrieval.refresh_bm25_index() == 2

    # Step 7: Verify PDF B searchable with exact metadata & PDF A never reappears
    final = restarted_retrieval.search(query="supervised labelled training", top_k=4)
    assert final.retrieval_mode == "hybrid"
    assert final.results[0].document_id == "doc_b"
    assert final.results[0].filename == "Machine_Learning.pdf"
    assert final.results[0].page_number == 8
    assert final.results[0].chunk_id.startswith("doc_b_chunk_")
    assert restarted_retrieval.get_health().is_consistent is True
    assert all(r.document_id != "doc_a" for r in final.results)


def test_honest_degraded_modes_and_total_outage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, _c, _u, _p, _i, _store, _emb, pipeline, _doc, bm25, dense, retrieval = _build_stack(tmp_path)
    _seed_doc(db_path, "doc_1", "one.pdf", "h1")
    pipeline.process_document(
        {
            "document_id": "doc_1",
            "original_filename": "one.pdf",
            "total_pages": 1,
            "pages": [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Supervised learning trains models."}],
        }
    )
    retrieval.refresh_bm25_index()

    # BM25 fails -> dense_only + degraded=True (NEVER labeled "hybrid")
    monkeypatch.setattr(bm25, "search", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("BM25 broken")))
    r_dense_only = retrieval.search(query="supervised")
    assert r_dense_only.retrieval_mode == "dense_only"
    assert r_dense_only.degraded is True
    assert r_dense_only.warnings

    # Restore BM25, break Dense -> bm25_only + degraded=True
    monkeypatch.undo()
    monkeypatch.setattr(dense, "search", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Dense broken")))
    r_bm25_only = retrieval.search(query="supervised")
    assert r_bm25_only.retrieval_mode == "bm25_only"
    assert r_bm25_only.degraded is True

    # Both fail -> RetrievalUnavailableError (503 in API)
    monkeypatch.setattr(bm25, "search", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("BM25 broken")))
    with pytest.raises(RetrievalUnavailableError):
        retrieval.search(query="supervised")


def test_retrieval_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path, _c, _u, _p, _i, _store, _emb, pipeline, _doc, _bm25, _dense, retrieval = _build_stack(tmp_path)
    _seed_doc(db_path, "doc_api", "api.pdf", "hash_api")
    pipeline.process_document(
        {
            "document_id": "doc_api",
            "original_filename": "api.pdf",
            "total_pages": 1,
            "pages": [{"page_number": 3, "extraction_method": "pymupdf", "cleaned_content": "HTTP 403 Forbidden error code."}],
        }
    )
    retrieval.refresh_bm25_index()
    monkeypatch.setattr(retrieval_api, "get_retrieval_service", lambda: retrieval)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as c:
            r_health = await c.get("/api/retrieval/health")
            r_ok = await c.post("/api/retrieval/search", json={"query": "HTTP 403", "top_k": 3})
            r_empty = await c.post("/api/retrieval/search", json={"query": "   "})
            r_404 = await c.post("/api/retrieval/search", json={"query": "HTTP 403", "document_ids": ["doc_missing"]})
            return r_health, r_ok, r_empty, r_404

    r_health, r_ok, r_empty, r_404 = asyncio.run(_run())
    assert r_health.status_code == 200
    assert r_health.json()["bm25_ready"] is True
    assert r_health.json()["is_consistent"] is True
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["retrieval_mode"] == "hybrid"
    assert body["results"][0]["page_number"] == 3
    assert body["timings_ms"]["total"] >= 0.0
    assert r_empty.status_code == 400
    assert r_404.status_code == 404
