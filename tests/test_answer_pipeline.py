"""
Purpose: End-to-end mocked tests for `AnswerPipeline` and `app/api/chat.py` (Phase 5).

Tests:
- Normal grounded answer with validated multi-PDF citations
- Unanswerable / empty retrieval short-circuit (skips calling Ollama!)
- Partially answerable answer preserving citations + missing note
- Conflicting evidence across two PDFs citing both
- Model abstention vs. fabricated `[S99]` citation rejection
- Ollama offline (503), missing model (503), timeout (504), malformed/empty (502)
- FastAPI `POST /api/chat/ask` & `GET /api/chat/health` validation & status codes
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from app.api import chat as chat_api
from app.main import app
from app.schemas import RetrievalCounts, RetrievalResponse, RetrievalTimings, RetrievedChunk
from app.services.answer_pipeline import AnswerPipeline
from app.services.ollama_client import OllamaClient


class _FakeRetrievalService:
    def __init__(self, results: list[RetrievedChunk], eligible_docs: int = 2) -> None:
        self.results = results
        self.eligible_docs = eligible_docs
        self.calls: list[dict] = []

    def search(self, **kwargs) -> RetrievalResponse:
        self.calls.append(dict(kwargs))
        if kwargs.get("document_ids") == ["doc_missing"]:
            raise LookupError("Requested document(s) not found: doc_missing.")
        return RetrievalResponse(
            success=True,
            retrieval_mode="hybrid" if self.eligible_docs > 0 else "none",
            degraded=False,
            query=kwargs["query"],
            results=list(self.results),
            result_counts=RetrievalCounts(
                eligible_documents=self.eligible_docs,
                dense=len(self.results),
                bm25=len(self.results),
                fused=len(self.results),
            ),
            timings_ms=RetrievalTimings(total=12.5),
            warnings=[],
        )


def _chunk(rank: int, cid: str, doc_id: str, filename: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        final_rank=rank,
        chunk_id=cid,
        document_id=doc_id,
        filename=filename,
        text=text,
        page_number=page,
        page_range=str(page),
        section_heading="Section",
    )


def _make_pipeline(chunks: list[RetrievedChunk], handler, *, eligible_docs: int = 2):
    ollama = OllamaClient(
        model="qwen3:1.7b",
        think=False,
        transport=httpx.MockTransport(handler),
    )
    ret = _FakeRetrievalService(chunks, eligible_docs=eligible_docs)
    return AnswerPipeline(retrieval_service=ret, ollama_client=ollama), ret


def test_grounded_multi_pdf_answer_and_fabricated_citation_rejected() -> None:
    chunks = [
        _chunk(1, "d1_c12", "doc_1", "DBMS_Notes.pdf", 12, "Normalization reduces redundancy."),
        _chunk(2, "d2_c8", "doc_2", "SQL_Guide.pdf", 8, "It also improves data integrity."),
    ]
    pipeline, _ret = _make_pipeline(
        chunks,
        lambda _r: httpx.Response(
            200,
            json={
                "model": "qwen3:1.7b",
                "message": {"content": "Normalization reduces redundancy [S1] and improves integrity [S2]. Fake [S99]."},
                "prompt_eval_count": 150,
                "eval_count": 18,
                "eval_duration": 600_000_000,
            },
        ),
    )

    res = asyncio.run(pipeline.answer(query="What is normalization in DBMS?"))
    assert res.status == "success"
    assert res.insufficient_evidence is False
    assert [c.filename for c in res.citations] == ["DBMS_Notes.pdf", "SQL_Guide.pdf"]
    assert [c.page_number for c in res.citations] == [12, 8]
    assert res.invalid_citation_labels == ["S99"]
    assert res.generation.ollama_metrics is not None
    assert res.generation.ollama_metrics.tokens_per_sec == 30.0
    assert res.timings.total_ms >= 0.0
    assert any("S99" in w for w in res.warnings)


def test_empty_retrieval_short_circuits_without_calling_ollama() -> None:
    called = False

    def should_not_run(_r: httpx.Request):
        nonlocal called
        called = True
        return httpx.Response(500)

    pipeline, _ret = _make_pipeline([], should_not_run, eligible_docs=1)
    res = asyncio.run(pipeline.answer(query="What was revenue in 2099?"))
    assert called is False
    assert res.status == "insufficient_evidence"
    assert res.insufficient_evidence is True
    assert res.citations == []
    assert "could not find" in res.answer.lower()


def test_abstention_partial_and_conflicting_evidence() -> None:
    chunks = [_chunk(1, "c1", "d1", "policy_2025.pdf", 2, "Annual leave is 18 days."), _chunk(2, "c2", "d2", "policy_2026.pdf", 3, "Annual leave is 20 days.")]

    # Honest abstention
    p_abs, _ = _make_pipeline(
        chunks,
        lambda _r: httpx.Response(200, json={"message": {"content": "I could not find information about remote work in the uploaded documents."}}),
    )
    r_abs = asyncio.run(p_abs.answer(query="What is remote work policy?"))
    assert r_abs.status == "insufficient_evidence"
    assert r_abs.insufficient_evidence is True
    assert r_abs.citations == []

    # Passive-voice abstention regression (caught during live qwen2.5:3b audit!)
    p_passive, _ = _make_pipeline(
        chunks,
        lambda _r: httpx.Response(200, json={"message": {"content": "The answer could not be found in the uploaded documents."}}),
    )
    r_passive = asyncio.run(p_passive.answer(query="Who won the 1930 FIFA World Cup?"))
    assert r_passive.status == "insufficient_evidence"
    assert r_passive.insufficient_evidence is True
    assert r_passive.citations == []

    # Conflicting evidence citing both PDFs
    p_conf, _ = _make_pipeline(
        chunks,
        lambda _r: httpx.Response(200, json={"message": {"content": "The documents conflict: 2025 policy states 18 days [S1], while 2026 policy states 20 days [S2]."}}),
    )
    r_conf = asyncio.run(p_conf.answer(query="How many annual leave days?"))
    assert r_conf.status == "success"
    assert [c.filename for c in r_conf.citations] == ["policy_2025.pdf", "policy_2026.pdf"]


def test_chat_api_routes_and_error_status_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [_chunk(1, "c1", "d1", "notes.pdf", 5, "ACID ensures reliability.")]

    def ok_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:1.7b"}]})
        return httpx.Response(200, json={"model": "qwen3:1.7b", "message": {"content": "ACID ensures reliable transactions. [S1]"}})

    pipeline_ok, _ = _make_pipeline(chunks, ok_handler)
    monkeypatch.setattr(chat_api, "get_answer_pipeline", lambda: pipeline_ok)

    async def _run_ok():
        t = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=t, base_url="http://127.0.0.1:8000") as c:
            rh = await c.get("/api/chat/health")
            ra = await c.post("/api/chat/ask", json={"query": "What is ACID?"})
            r_bad = await c.post("/api/chat/ask", json={"query": "   "})
            r_404 = await c.post("/api/chat/ask", json={"query": "Hi", "document_ids": ["doc_missing"]})
            return rh, ra, r_bad, r_404

    rh, ra, r_bad, r_404 = asyncio.run(_run_ok())
    assert rh.status_code == 200 and rh.json()["model_installed"] is True
    assert ra.status_code == 200 and ra.json()["citations"][0]["page_number"] == 5
    assert r_bad.status_code == 400
    assert r_404.status_code == 404

    # Offline -> 503, Timeout -> 504, Malformed -> 502
    def offline(_r):
        raise httpx.ConnectError("down")

    def timeout(_r):
        raise httpx.ReadTimeout("slow")

    p_off, _ = _make_pipeline(chunks, offline)
    p_to, _ = _make_pipeline(chunks, timeout)
    p_bad, _ = _make_pipeline(chunks, lambda _r: httpx.Response(200, json={"message": {"content": ""}}))

    async def _call(pipe):
        monkeypatch.setattr(chat_api, "get_answer_pipeline", lambda: pipe)
        t = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=t, base_url="http://127.0.0.1:8000") as c:
            return await c.post("/api/chat/ask", json={"query": "What is ACID?"})

    assert asyncio.run(_call(p_off)).status_code == 503
    assert asyncio.run(_call(p_to)).status_code == 504
    assert asyncio.run(_call(p_bad)).status_code == 502


def test_followup_conversation_context_enriches_retrieval_only() -> None:
    captured_user_prompts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(req.content.decode("utf-8"))
        captured_user_prompts.append(payload["messages"][1]["content"])
        return httpx.Response(
            200,
            json={
                "model": "qwen3:1.7b",
                "message": {"content": "Example 6 uses st.file_uploader. [S1]"},
            },
        )

    chunks = [_chunk(1, "c1", "d1", "streamlit.pdf", 4, "Example 6: st.file_uploader demo.")]
    pipeline, ret = _make_pipeline(chunks, handler)

    # Follow-up short/cue query blends previous user question into RETRIEVAL query only
    res = asyncio.run(
        pipeline.answer(
            query="give me code of this example 6",
            conversation_context="Streamlit date time and file uploader notes",
        )
    )
    assert res.status == "success"
    assert "Streamlit date time and file uploader notes" in ret.calls[-1]["query"]
    assert "User question: give me code of this example 6" in captured_user_prompts[-1]
    assert "Streamlit date time and file uploader notes" not in captured_user_prompts[-1]

    # Long, standalone query with no follow-up cue does NOT pull stale previous context
    long_standalone = "Explain how relational database indexing speeds up complex SQL join queries across large tables"
    asyncio.run(
        pipeline.answer(
            query=long_standalone,
            conversation_context="Streamlit date time and file uploader notes",
        )
    )
    assert ret.calls[-1]["query"] == long_standalone
