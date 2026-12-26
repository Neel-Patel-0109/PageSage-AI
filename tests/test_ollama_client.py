"""
Purpose: Mocked async HTTP tests for `app/services/ollama_client.py`.

Uses `httpx.MockTransport` so NO live Ollama model download or network call
is required during unit tests.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.services.ollama_client import (
    GenerationTimeoutError,
    InvalidGenerationResponseError,
    ModelNotInstalledError,
    OllamaClient,
    OllamaUnavailableError,
)


def _mock_client(handler, **kwargs) -> OllamaClient:
    return OllamaClient(
        base_url="http://localhost:11434",
        model="qwen3:1.7b",
        temperature=0.2,
        num_ctx=4096,
        max_output_tokens=512,
        timeout=10.0,
        think=False,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_chat_success_payload_and_metrics_conversion() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "qwen3:1.7b",
                "message": {"role": "assistant", "content": "Normalization reduces redundancy. [S1]"},
                "prompt_eval_count": 120,
                "eval_count": 10,
                "load_duration": 50_000_000,
                "prompt_eval_duration": 100_000_000,
                "eval_duration": 500_000_000,
                "total_duration": 650_000_000,
            },
        )

    client = _mock_client(handler)
    res = asyncio.run(client.chat([{"role": "user", "content": "What is normalization?"}]))

    assert captured["path"] == "/api/chat"
    assert captured["body"]["model"] == "qwen3:1.7b"
    assert captured["body"]["stream"] is False
    assert captured["body"]["think"] is False
    assert captured["body"]["options"]["num_ctx"] == 4096
    assert captured["body"]["options"]["num_predict"] == 512
    assert captured["body"]["options"]["temperature"] == 0.2

    assert res.text == "Normalization reduces redundancy. [S1]"
    assert res.metrics.prompt_eval_count == 120
    assert res.metrics.eval_count == 10
    assert res.metrics.load_duration_ms == 50.0
    assert res.metrics.eval_duration_ms == 500.0
    assert res.metrics.tokens_per_sec == 20.0


def test_think_block_stripped_defensively_and_health_check() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        return httpx.Response(
            200,
            json={"model": "qwen3:1.7b", "message": {"content": "<think>internal</think>Final answer. [S1]"}},
        )

    client = _mock_client(handler)
    health = asyncio.run(client.check_health())
    assert health["ollama_available"] is True
    assert health["model_installed"] is False
    assert "qwen2.5:3b" in health["installed_models"]

    res = asyncio.run(client.chat([{"role": "user", "content": "Hi"}]))
    assert res.text == "Final answer. [S1]"
    assert res.think_block_stripped is True


def test_error_cases_unavailable_missing_model_timeout_invalid_empty() -> None:
    def fail_connect(_req: httpx.Request):
        raise httpx.ConnectError("Connection refused")

    def fail_timeout(_req: httpx.Request):
        raise httpx.ReadTimeout("Timed out")

    with pytest.raises(OllamaUnavailableError):
        asyncio.run(_mock_client(fail_connect).chat([{"role": "user", "content": "hi"}]))

    with pytest.raises(GenerationTimeoutError):
        asyncio.run(_mock_client(fail_timeout).chat([{"role": "user", "content": "hi"}]))

    with pytest.raises(ModelNotInstalledError):
        asyncio.run(
            _mock_client(lambda _r: httpx.Response(404, json={"error": "model not found"})).chat(
                [{"role": "user", "content": "hi"}]
            )
        )

    with pytest.raises(InvalidGenerationResponseError, match="invalid JSON"):
        asyncio.run(
            _mock_client(lambda _r: httpx.Response(200, content=b"not-json")).chat(
                [{"role": "user", "content": "hi"}]
            )
        )

    with pytest.raises(InvalidGenerationResponseError, match="empty answer"):
        asyncio.run(
            _mock_client(lambda _r: httpx.Response(200, json={"message": {"content": "   "}})).chat(
                [{"role": "user", "content": "hi"}]
            )
        )

    with pytest.raises(InvalidGenerationResponseError, match="missing 'message.content'"):
        asyncio.run(
            _mock_client(lambda _r: httpx.Response(200, json={"done": True})).chat(
                [{"role": "user", "content": "hi"}]
            )
        )
