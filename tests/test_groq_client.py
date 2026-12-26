"""
Purpose: Mocked unit and FastAPI route tests for optional Groq Cloud support
(`app/services/groq_client.py`, `AnswerPipeline` provider switching, and
`app/api/chat.py` allowlist & error mapping).

No real network calls or API keys are required.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.api import chat as chat_api
from app.main import app
from app.schemas import RetrievalCounts, RetrievalResponse, RetrievalTimings, RetrievedChunk
from app.services.answer_pipeline import AnswerPipeline
from app.services.groq_client import (
    GroqClient,
    GroqInvalidResponseError,
    GroqNotConfiguredError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUnavailableError,
)
from app.services.ollama_client import OllamaClient


class _FakeRetrievalService:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results

    def search(self, **kwargs) -> RetrievalResponse:
        return RetrievalResponse(
            success=True,
            retrieval_mode="hybrid",
            degraded=False,
            query=kwargs["query"],
            results=list(self.results),
            result_counts=RetrievalCounts(
                eligible_documents=1,
                dense=len(self.results),
                bm25=len(self.results),
                fused=len(self.results),
            ),
            timings_ms=RetrievalTimings(total=8.0),
            warnings=[],
        )


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        final_rank=1,
        chunk_id="d1_c1",
        document_id="doc_1",
        filename="DBMS_Notes.pdf",
        text="Normalization reduces redundancy and improves integrity.",
        page_number=12,
        page_range="12",
        section_heading="Normalization",
    )


def test_groq_client_payload_models_and_metrics() -> None:
    seen_payloads: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == "Bearer gsk_test_dummy"
        payload = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal reasoning</think>Normalization reduces redundancy. [S1]"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 20,
                    "prompt_time": 0.05,
                    "completion_time": 0.02,
                    "total_time": 0.07,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    messages = [{"role": "user", "content": "What is normalization?"}]

    # GPT-OSS family sets reasoning_effort="low"
    gpt_client = GroqClient(api_key="gsk_test_dummy", model="openai/gpt-oss-20b", transport=transport)
    res_gpt = asyncio.run(gpt_client.chat(messages))
    assert seen_payloads[-1]["reasoning_effort"] == "low"
    assert seen_payloads[-1]["max_completion_tokens"] >= 1024
    assert res_gpt.text == "Normalization reduces redundancy. [S1]"
    assert res_gpt.think_block_stripped is True
    assert res_gpt.metrics.tokens_per_sec == 1000.0

    # Qwen family sets reasoning_format="parsed"
    qwen_client = GroqClient(api_key="gsk_test_dummy", model="qwen/qwen3.8-27b", transport=transport)
    res_qwen = asyncio.run(qwen_client.chat(messages))
    assert seen_payloads[-1]["reasoning_format"] == "parsed"
    assert res_qwen.model == "qwen/qwen3.8-27b"


def test_groq_client_error_handling_never_leaks_key() -> None:
    secret = "gsk_super_secret_should_never_leak"

    # Missing API key
    with pytest.raises(GroqNotConfiguredError):
        asyncio.run(GroqClient(api_key="").chat([{"role": "user", "content": "hi"}]))

    # 401 invalid key
    c401 = GroqClient(
        api_key=secret,
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"error": {"message": f"bad {secret}"}})),
    )
    with pytest.raises(GroqInvalidResponseError) as exc_info:
        asyncio.run(c401.chat([{"role": "user", "content": "hi"}]))
    assert secret not in str(exc_info.value)

    # 429 rate limit
    c429 = GroqClient(
        api_key=secret,
        transport=httpx.MockTransport(lambda _r: httpx.Response(429, json={"error": {"message": "Rate limit"}})),
    )
    with pytest.raises(GroqRateLimitError):
        asyncio.run(c429.chat([{"role": "user", "content": "hi"}]))

    # 500 server error
    c500 = GroqClient(
        api_key=secret,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    with pytest.raises(GroqUnavailableError):
        asyncio.run(c500.chat([{"role": "user", "content": "hi"}]))

    # Timeout
    def _timeout(_r):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(GroqTimeoutError):
        asyncio.run(GroqClient(api_key=secret, transport=httpx.MockTransport(_timeout)).chat([{"role": "user", "content": "hi"}]))


def test_chat_route_provider_switching_allowlist_and_secret_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "gsk_route_secret_12345"

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:1.7b"}]})
        return httpx.Response(200, json={"model": "qwen3:1.7b", "message": {"content": "Local answer. [S1]"}})

    def groq_handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"message": {"content": "Groq cloud answer. [S1]"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "completion_time": 0.01},
            },
        )

    pipeline = AnswerPipeline(
        retrieval_service=_FakeRetrievalService([_sample_chunk()]),
        ollama_client=OllamaClient(model="qwen3:1.7b", think=False, transport=httpx.MockTransport(ollama_handler)),
    )
    monkeypatch.setattr(chat_api, "get_answer_pipeline", lambda: pipeline)
    monkeypatch.setattr(
        chat_api,
        "settings",
        chat_api.settings.__class__(**{**chat_api.settings.__dict__, "groq_api_key": secret, "groq_model": "qwen/qwen3.8-27b"}),
    )
    monkeypatch.setattr(
        chat_api,
        "get_groq_client",
        lambda *, model: GroqClient(api_key=secret, model=model, transport=httpx.MockTransport(groq_handler)),
    )

    async def _run():
        t = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=t, base_url="http://127.0.0.1:8000") as c:
            rh = await c.get("/api/chat/health")
            r_local = await c.post("/api/chat/ask", json={"query": "What is normalization?"})
            r_groq = await c.post(
                "/api/chat/ask",
                json={"query": "What is normalization?", "provider": "groq", "model": "qwen/qwen3.8-27b"},
            )
            r_bad_prov = await c.post("/api/chat/ask", json={"query": "Hi", "provider": "openai"})
            r_bad_model = await c.post(
                "/api/chat/ask",
                json={"query": "Hi", "provider": "groq", "model": "openai/gpt-oss-20b"},
            )
            return rh, r_local, r_groq, r_bad_prov, r_bad_model

    rh, r_local, r_groq, r_bad_prov, r_bad_model = asyncio.run(_run())
    assert rh.status_code == 200
    assert secret not in rh.text
    health_json = rh.json()
    assert health_json["default_provider"] == "ollama"
    assert health_json["groq_configured"] is True
    assert len(health_json["providers"]) == 2
    assert [p["model"] for p in health_json["providers"]] == ["qwen3:1.7b", "qwen/qwen3.8-27b"]

    assert r_local.status_code == 200
    assert r_local.json()["generation"]["provider"] == "ollama"
    assert r_local.json()["citations"][0]["page_number"] == 12

    assert r_groq.status_code == 200
    assert r_groq.json()["generation"]["provider"] == "groq"
    assert r_groq.json()["generation"]["model"] == "qwen/qwen3.8-27b"
    assert r_groq.json()["citations"][0]["filename"] == "DBMS_Notes.pdf"
    assert r_groq.json()["citations"][0]["page_number"] == 12

    assert r_bad_prov.status_code == 400
    assert r_bad_model.status_code == 400

    # Verify missing key returns 503 cleanly
    monkeypatch.setattr(
        chat_api,
        "get_groq_client",
        lambda *, model: GroqClient(api_key="", model=model),
    )

    async def _run_no_key():
        t = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=t, base_url="http://127.0.0.1:8000") as c:
            return await c.post("/api/chat/ask", json={"query": "Hi", "provider": "groq"})

    assert asyncio.run(_run_no_key()).status_code == 503
