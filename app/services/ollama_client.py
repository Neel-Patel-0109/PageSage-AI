"""
Purpose: Non-blocking async HTTP client for local Ollama (`/api/chat`, `/api/tags`).

Why async (`httpx.AsyncClient`)?
On a CPU-only laptop, generating an answer takes several seconds. Using async
HTTP ensures FastAPI/Uvicorn does NOT freeze the entire event loop — health
checks, document lists, and other lightweight requests remain responsive while
Ollama is generating.

Only local Ollama is implemented here (no cloud providers, no API keys).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.schemas import OllamaMetrics

logger = logging.getLogger("pagesage.ollama")

# Defensively clean leaked <think>...</think> blocks if a reasoning model emits them
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class OllamaError(RuntimeError):
    """Base exception for local Ollama communication or response failures."""


class OllamaUnavailableError(OllamaError):
    """Raised when Ollama is not running or cannot be reached locally."""


class ModelNotInstalledError(OllamaError):
    """Raised when the configured model (e.g. `qwen3:1.7b`) is not pulled in Ollama."""


class GenerationTimeoutError(OllamaError):
    """Raised when Ollama takes longer than the configured request timeout."""


class InvalidGenerationResponseError(OllamaError):
    """Raised when Ollama returns malformed JSON, missing fields, or empty text."""


@dataclass(frozen=True)
class GenerationResult:
    """Normalized answer text and native runtime metrics returned by Ollama."""

    text: str
    model: str
    think_enabled: bool
    metrics: OllamaMetrics
    think_block_stripped: bool = False


def _ns_to_ms(value: Any) -> float | None:
    """Convert Ollama nanosecond duration integers into rounded milliseconds."""
    if isinstance(value, (int, float)) and value >= 0:
        return round(float(value) / 1_000_000.0, 2)
    return None


def _parse_metrics(payload: dict[str, Any]) -> OllamaMetrics:
    """Extract real performance metrics returned by Ollama `/api/chat`."""
    prompt_count = payload.get("prompt_eval_count")
    eval_count = payload.get("eval_count")
    eval_ns = payload.get("eval_duration")

    tokens_per_sec: float | None = None
    if isinstance(eval_count, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0:
        tokens_per_sec = round(eval_count / (float(eval_ns) / 1_000_000_000.0), 2)

    return OllamaMetrics(
        prompt_eval_count=int(prompt_count) if isinstance(prompt_count, int) else None,
        eval_count=int(eval_count) if isinstance(eval_count, int) else None,
        load_duration_ms=_ns_to_ms(payload.get("load_duration")),
        prompt_eval_duration_ms=_ns_to_ms(payload.get("prompt_eval_duration")),
        eval_duration_ms=_ns_to_ms(eval_ns),
        total_duration_ms=_ns_to_ms(payload.get("total_duration")),
        tokens_per_sec=tokens_per_sec,
    )


class OllamaClient:
    """Isolated async client communicating with the local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3:1.7b",
        temperature: float = 0.2,
        num_ctx: int = 4096,
        max_output_tokens: int = 1024,
        timeout: float = 120.0,
        think: bool = False,
        keep_alive: str = "5m",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or "http://localhost:11434").strip().rstrip("/")
        self.model = (model or "qwen3:1.7b").strip()
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.max_output_tokens = int(max_output_tokens)
        self.timeout = float(timeout)
        self.think = bool(think)
        self.keep_alive = (keep_alive or "5m").strip()
        self._transport = transport

    def _client(self, *, timeout_seconds: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds if timeout_seconds is not None else self.timeout),
            transport=self._transport,
        )

    async def check_health(self) -> dict[str, Any]:
        """
        Check Ollama reachability and whether `self.model` is installed locally
        via `GET /api/tags` (never triggers a download).
        """
        try:
            async with self._client(timeout_seconds=min(self.timeout, 10.0)) as client:
                response = await client.get("/api/tags")
        except Exception as exc:
            return {
                "ollama_available": False,
                "model_installed": False,
                "installed_models": [],
                "warning": f"Cannot reach Ollama at {self.base_url} ({type(exc).__name__}). Is Ollama running?",
            }

        if response.status_code != 200:
            return {
                "ollama_available": False,
                "model_installed": False,
                "installed_models": [],
                "warning": f"Ollama health check returned HTTP {response.status_code}.",
            }

        try:
            data = response.json()
            models_raw = data.get("models") or []
            installed = sorted(
                str(m.get("name"))
                for m in models_raw
                if isinstance(m, dict) and m.get("name")
            )
        except Exception as exc:
            return {
                "ollama_available": True,
                "model_installed": False,
                "installed_models": [],
                "warning": f"Ollama returned malformed model list ({type(exc).__name__}).",
            }

        target_lower = self.model.lower()
        target_with_latest = target_lower if ":" in target_lower else f"{target_lower}:latest"
        is_installed = any(
            m.lower() == target_lower or m.lower() == target_with_latest
            for m in installed
        )
        warning = None
        if not is_installed:
            warning = f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}"

        return {
            "ollama_available": True,
            "model_installed": is_installed,
            "installed_models": installed,
            "warning": warning,
        }

    async def chat(self, messages: list[dict[str, str]]) -> GenerationResult:
        """
        Send a non-streaming grounded chat request to Ollama `/api/chat`.

        Uses top-level `think: self.think` (verified Ollama Qwen3 API parameter)
        and conservative CPU-friendly `options`.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_output_tokens,
            },
        }

        try:
            async with self._client() as client:
                response = await client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise GenerationTimeoutError(
                f"Ollama generation timed out after {self.timeout:.0f}s for model '{self.model}'."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Could not connect to Ollama at {self.base_url}. Make sure Ollama is running."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Ollama HTTP error ({type(exc).__name__})."
            ) from exc

        if response.status_code == 404:
            raise ModelNotInstalledError(
                f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}"
            )

        if response.status_code != 200:
            err_text = ""
            try:
                err_json = response.json()
                err_text = str(err_json.get("error") or "")
            except Exception:
                err_text = response.text[:200]
            if "not found" in err_text.lower():
                raise ModelNotInstalledError(
                    f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}"
                )
            raise InvalidGenerationResponseError(
                f"Ollama returned HTTP {response.status_code}: {err_text or 'unexpected error'}."
            )

        try:
            data = response.json()
        except Exception as exc:
            raise InvalidGenerationResponseError("Ollama returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise InvalidGenerationResponseError("Ollama returned an unexpected JSON shape.")

        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise InvalidGenerationResponseError("Ollama response is missing 'message.content'.")

        raw_content = message["content"]
        think_stripped = False
        cleaned_content = raw_content
        if "<think>" in raw_content.lower():
            cleaned_content = _THINK_BLOCK_RE.sub("", raw_content)
            think_stripped = cleaned_content != raw_content

        cleaned_content = cleaned_content.strip()
        if not cleaned_content:
            raise InvalidGenerationResponseError("Ollama returned an empty answer.")

        metrics = _parse_metrics(data)
        return GenerationResult(
            text=cleaned_content,
            model=str(data.get("model") or self.model),
            think_enabled=self.think,
            metrics=metrics,
            think_block_stripped=think_stripped,
        )
