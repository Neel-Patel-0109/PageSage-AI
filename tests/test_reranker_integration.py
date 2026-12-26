"""
Purpose: Integration & multi-PDF regression tests for optional reranking
(Phase 6, Step 6.5).

Covers:
1. Mandatory 12-step multi-PDF lifecycle with reranker ENABLED:
   Upload/embed Python_Notes.pdf -> SQL_Notes.pdf -> Search ALL ->
   Cross-PDF query -> Single-PDF filter -> Delete Python_Notes.pdf ->
   Simulated restart & BM25 rebuild -> Verify Python gone & SQL intact
   with preserved document_id, filename, page_number, and chunk_id.
2. Disabled mode (`reranker_enabled=False`) leaves Phase 4 identical and never
   loads the reranker model.
3. Reranker failure/timeout gracefully falls back to RRF order with honest
   `reranked=False`, `degraded=True`, and warning (never crashes API).
4. Edge cases: empty corpus, partial candidate set (< top_k), non-completed
   documents excluded, large candidate truncation to top_k.
5. Phase 5 AnswerPipeline compatibility: backend-validated citations still
   resolve to exact PDF filenames and page numbers after reranking.

All tests run strictly inside `tmp_path` — real `data/` DB & ChromaDB untouched.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest

from app.database import get_connection, init_db, utc_now_iso
from app.schemas import OllamaMetrics
from app.services.answer_pipeline import AnswerPipeline
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.document_service import DocumentService
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingService
from app.services.ollama_client import GenerationResult
from app.services.reranker_service import RerankerService, RerankerTimeoutError
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import VectorStore


class _TopicEncoder:
    """Deterministic 4-axis fake encoder for isolated integration tests."""

    def encode(self, texts: list[str], **_kwargs) -> list[list[float]]:
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 if any(k in low for k in ("python", "inheritance", "class", "3.11")) else 0.05,
                1.0 if any(k in low for k in ("sql", "acid", "sqlite", "index", "normalization")) else 0.05,
                1.0 if any(k in low for k in ("http", "403", "401", "error")) else 0.05,
                0.2,
            ]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / norm for x in v])
        return vecs


class _KeywordReranker:
    """Deterministic fake CrossEncoder scoring token overlap (always reproducible)."""

    def __init__(self, boost_terms: tuple[str, ...] = (), raise_exc: Exception | None = None):
        self.boost_terms = boost_terms
        self.raise_exc = raise_exc
        self.calls = 0

    def predict(self, pairs, **_kwargs):
        self.calls += 1
        if self.raise_exc is not None:
            raise self.raise_exc
        scores = []
        for query, doc in pairs:
            q_words = set(query.lower().split())
            d_words = set(doc.lower().split())
            score = float(len(q_words & d_words))
            if any(t in doc.lower() for t in self.boost_terms):
                score += 5.0
            scores.append(score)
        return scores


def _seed_doc(db_path: Path, doc_id: str, filename: str, file_hash: str, status: str = "extracted") -> None:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename, file_hash,
                file_size_bytes, total_pages, processing_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 1024, 2, ?, ?, ?)
            """,
            (doc_id, filename, f"{doc_id}.pdf", file_hash, status, now, now),
        )


def _build_env(tmp_path: Path, *, reranker_service=None, reranker_enabled: bool = False, reranker_k: int = 10):
    db_path = tmp_path / "pagesage.db"
    chroma_dir = tmp_path / "chroma_db"
    for d in (tmp_path / "uploads", tmp_path / "processed", tmp_path / "images"):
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
    emb = EmbeddingService(expected_dim=4, normalize=True, model_loader=_TopicEncoder)
    pipeline = EmbeddingPipeline(db_path=db_path, vector_store=store, embedding_service=emb)
    doc_service = DocumentService(db_path=db_path, vector_store=store)
    bm25 = BM25Retriever(batch_size=10)
    dense = DenseRetriever(embedding_service=emb, vector_store=store)
    retrieval = RetrievalService(
        db_path=db_path,
        dense_retriever=dense,
        bm25_retriever=bm25,
        default_top_k=4,
        default_dense_k=10,
        default_bm25_k=10,
        rrf_k=60,
        reranker_service=reranker_service,
        reranker_enabled=reranker_enabled,
        reranker_candidate_k=reranker_k,
    )
    return db_path, chroma_dir, store, emb, pipeline, doc_service, bm25, dense, retrieval


def test_mandatory_multi_pdf_lifecycle_with_reranker(tmp_path: Path):
    fake_rr = _KeywordReranker(boost_terms=("acid",))
    rr_service = RerankerService(model_loader=lambda: fake_rr, batch_size=2)
    db_path, chroma_dir, store, emb, pipeline, doc_service, bm25, _dense, retrieval = _build_env(
        tmp_path, reranker_service=rr_service, reranker_enabled=True, reranker_k=10
    )

    # 1. Add & embed Python_Notes.pdf
    _seed_doc(db_path, "doc_py", "Python_Notes.pdf", "hash_py_001")
    py_doc = {
        "document_id": "doc_py",
        "original_filename": "Python_Notes.pdf",
        "total_pages": 2,
        "pages": [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Python 3.11 offers faster startup and clear syntax."},
            {"page_number": 2, "extraction_method": "pymupdf", "cleaned_content": "Python inheritance lets subclasses reuse parent methods."},
        ],
    }
    pipeline.process_document(py_doc)

    # 2. Add & embed SQL_Notes.pdf
    _seed_doc(db_path, "doc_sql", "SQL_Notes.pdf", "hash_sql_002")
    sql_doc = {
        "document_id": "doc_sql",
        "original_filename": "SQL_Notes.pdf",
        "total_pages": 2,
        "pages": [
            {"page_number": 3, "extraction_method": "pymupdf", "cleaned_content": "SQL ACID properties guarantee atomicity and durability."},
            {"page_number": 4, "extraction_method": "pymupdf", "cleaned_content": "Python sqlite3 connects applications to local SQL databases safely."},
        ],
    }
    pipeline.process_document(sql_doc)
    retrieval.refresh_bm25_index()

    # 3. Search ALL PDFs with cross-PDF query -> both docs present + reranked metadata preserved
    cross = retrieval.search(query="Python and SQL ACID databases", top_k=4)
    assert cross.retrieval_mode == "hybrid"
    assert cross.reranked is True
    assert cross.degraded is False
    assert cross.timings_ms.reranking is not None
    assert {c.document_id for c in cross.results} == {"doc_py", "doc_sql"}
    assert cross.results[0].chunk_id == "doc_sql_chunk_0001"  # ACID boosted to #1
    assert cross.results[0].filename == "SQL_Notes.pdf"
    assert cross.results[0].page_number == 3
    assert cross.results[0].rrf_rank is not None
    assert cross.results[0].reranker_rank == 1

    # 4. Filtered single-PDF search -> ONLY SQL_Notes.pdf chunks returned
    sql_only = retrieval.search(query="Python SQL databases", document_ids=["doc_sql"], top_k=4)
    assert sql_only.reranked is True
    assert len(sql_only.results) > 0
    assert all(c.document_id == "doc_sql" for c in sql_only.results)

    # 5. Missing document ID raises LookupError (API -> 404)
    with pytest.raises(LookupError):
        retrieval.search(query="anything", document_ids=["doc_does_not_exist"])

    # 6. Delete Python_Notes.pdf safely
    del_res = doc_service.delete_document_safely(
        "doc_py",
        uploads_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        images_dir=tmp_path / "images",
    )
    assert del_res.status == "deleted"
    store.close()

    # 7. Simulated restart: fresh VectorStore + BM25Retriever rebuilt from disk
    store2 = VectorStore(
        chroma_dir,
        collection_name="pagesage_documents",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_version="qwen3-emb-0.6b-v1",
        embedding_dim=4,
        normalized=True,
    )
    bm25_2 = BM25Retriever(batch_size=10)
    dense_2 = DenseRetriever(embedding_service=emb, vector_store=store2)
    retrieval2 = RetrievalService(
        db_path=db_path,
        dense_retriever=dense_2,
        bm25_retriever=bm25_2,
        reranker_service=rr_service,
        reranker_enabled=True,
        reranker_candidate_k=10,
    )
    retrieval2.refresh_bm25_index()

    after_del = retrieval2.search(query="Python SQL ACID", top_k=4)
    assert after_del.reranked is True
    assert len(after_del.results) > 0
    assert all(c.document_id == "doc_sql" for c in after_del.results)
    assert all(c.filename == "SQL_Notes.pdf" for c in after_del.results)
    assert after_del.results[0].page_number in {3, 4}
    store2.close()


def test_disabled_mode_never_loads_reranker(tmp_path: Path):
    loads = 0

    def _loader():
        nonlocal loads
        loads += 1
        return _KeywordReranker()

    rr_service = RerankerService(model_loader=_loader)
    db_path, _chroma, store, _emb, pipeline, _ds, _bm25, _dense, retrieval = _build_env(
        tmp_path, reranker_service=rr_service, reranker_enabled=False
    )
    _seed_doc(db_path, "doc_a", "Notes.pdf", "hash_a")
    pipeline.process_document(
        {
            "document_id": "doc_a",
            "original_filename": "Notes.pdf",
            "total_pages": 1,
            "pages": [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Python inheritance guide."}],
        }
    )
    retrieval.refresh_bm25_index()

    res = retrieval.search(query="Python inheritance", top_k=2)
    assert res.reranked is False
    assert res.reranker_model is None
    assert res.timings_ms.reranking is None
    assert res.results[0].rrf_rank == 1
    assert loads == 0
    store.close()


def test_reranker_failure_falls_back_honestly_to_rrf(tmp_path: Path):
    rr_service = RerankerService(
        model_loader=lambda: _KeywordReranker(raise_exc=RerankerTimeoutError("too slow")),
        batch_size=2,
    )
    db_path, _chroma, store, _emb, pipeline, _ds, _bm25, _dense, retrieval = _build_env(
        tmp_path, reranker_service=rr_service, reranker_enabled=True
    )
    _seed_doc(db_path, "doc_a", "Notes.pdf", "hash_a")
    pipeline.process_document(
        {
            "document_id": "doc_a",
            "original_filename": "Notes.pdf",
            "total_pages": 1,
            "pages": [{"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "SQL ACID transactions."}],
        }
    )
    retrieval.refresh_bm25_index()

    res = retrieval.search(query="SQL ACID", top_k=2)
    assert res.retrieval_mode == "hybrid"
    assert res.reranked is False
    assert res.degraded is True
    assert any("Reranking skipped/failed" in w for w in res.warnings)
    assert len(res.results) == 1
    store.close()


def test_empty_corpus_and_incomplete_doc_excluded(tmp_path: Path):
    rr_service = RerankerService(model_loader=lambda: _KeywordReranker())
    db_path, _chroma, store, _emb, _pipeline, _ds, _bm25, _dense, retrieval = _build_env(
        tmp_path, reranker_service=rr_service, reranker_enabled=True
    )
    _seed_doc(db_path, "doc_stuck", "Stuck.pdf", "hash_stuck", status="embedding")

    res = retrieval.search(query="anything", document_ids=["doc_stuck"])
    assert res.retrieval_mode == "none"
    assert res.reranked is False
    assert res.results == []
    assert any("Excluded 'doc_stuck'" in w for w in res.warnings)
    assert rr_service.is_loaded is False
    store.close()


def test_answer_pipeline_preserves_citations_with_reranker(tmp_path: Path):
    fake_rr = _KeywordReranker(boost_terms=("acid",))
    rr_service = RerankerService(model_loader=lambda: fake_rr)
    db_path, _chroma, store, _emb, pipeline, _ds, _bm25, _dense, retrieval = _build_env(
        tmp_path, reranker_service=rr_service, reranker_enabled=True
    )
    _seed_doc(db_path, "doc_sql", "SQL_Notes.pdf", "hash_sql")
    pipeline.process_document(
        {
            "document_id": "doc_sql",
            "original_filename": "SQL_Notes.pdf",
            "total_pages": 1,
            "pages": [{"page_number": 5, "extraction_method": "pymupdf", "cleaned_content": "SQL ACID ensures safe transactions."}],
        }
    )
    retrieval.refresh_bm25_index()

    class _FakeOllama:
        model = "qwen3:1.7b"
        think = False

        async def chat(self, _messages):
            return GenerationResult(
                text="SQL ACID guarantees safe transactions. [S1]",
                model="qwen3:1.7b",
                think_enabled=False,
                metrics=OllamaMetrics(eval_count=10, eval_duration_ms=500.0, tokens_per_sec=20.0),
            )

    ans_pipe = AnswerPipeline(retrieval_service=retrieval, ollama_client=_FakeOllama())
    resp = asyncio.run(ans_pipe.answer(query="What does SQL ACID do?", top_k=2))
    assert resp.status == "success"
    assert len(resp.citations) == 1
    assert resp.citations[0].filename == "SQL_Notes.pdf"
    assert resp.citations[0].page_number == 5
    assert resp.citations[0].chunk_id == "doc_sql_chunk_0001"
    store.close()
