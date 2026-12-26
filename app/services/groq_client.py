"""
Purpose: Optional async HTTP client for Groq Cloud API (`/chat/completions`).

Design decisions:
1. Reuses the already-installed `httpx.AsyncClient` — zero new SDK dependencies.
2. Returns the EXACT same `GenerationResult` dataclass as `OllamaClient`, so
   `AnswerPipeline`, prompt construction, `[S#]` citation validation, and
   honest abstention work identically across Local Ollama and Cloud Groq.
3. Strict secret hygiene: `GROQ_API_KEY` stays server-side in `.env`, is never
   logged, and is never included in exception messages or API responses.
4. Supports Groq's current production reasoning models safely:
   - `openai/gpt-oss-20b` / `openai/gpt-oss-120b` -> `reasoning_effort="low"`
   - `qwen/qwen3.8-27b` -> `reasoning_format="parsed"`
   - Defensive `<think>...</think>` stripping on any model output.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.schemas import OllamaMetrics
from app.services.ollama_client import GenerationResult

logger = logging.getLogger("pagesage.groq")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Active Groq production models verified for grounded RAG (legacy llama-3.1/3.3
# developer endpoints were deprecated by Groq in August 2026).
GROQ_ALLOWED_MODELS: tuple[str, ...] = ("qwen/qwen3.8-27b",)


class GroqError(RuntimeError):
    """Base exception for optional Groq API communication or response errors."""


class GroqNotConfiguredError(GroqError):
    """Raised when the user requests Groq without `GROQ_API_KEY` configured."""


class GroqRateLimitError(GroqError):
    """Raised when Groq returns HTTP 429 rate limiting."""


class GroqTimeoutError(GroqError):
    """Raised when a Groq request exceeds the configured timeout."""


class GroqUnavailableError(GroqError):
    """Raised when Groq cannot be reached or returns a 5xx server error."""


class GroqInvalidResponseError(GroqError):
    """Raised when Groq rejects credentials/payload or returns malformed/empty content."""


def _parse_groq_metrics(payload: dict[str, Any]) -> OllamaMetrics:
    """Convert Groq OpenAI-compatible `usage` fields into `OllamaMetrics`."""
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    completion_time_s = usage.get("completion_time")
    total_time_s = usage.get("total_time")
    prompt_time_s = usage.get("prompt_time")

    tokens_per_sec: float | None = None
    if (
        isinstance(completion_tokens, int)
        and isinstance(completion_time_s, (int, float))
        and completion_time_s > 0
    ):
        tokens_per_sec = round(completion_tokens / float(completion_time_s), 2)

    return OllamaMetrics(
        prompt_eval_count=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
        eval_count=int(completion_tokens) if isinstance(completion_tokens, int) else None,
        load_duration_ms=None,
        prompt_eval_duration_ms=(
            round(float(prompt_time_s) * 1000.0, 2)
            if isinstance(prompt_time_s, (int, float)) and prompt_time_s >= 0
            else None
        ),
        eval_duration_ms=(
            round(float(completion_time_s) * 1000.0, 2)
            if isinstance(completion_time_s, (int, float)) and completion_time_s >= 0
            else None
        ),
        total_duration_ms=(
            round(float(total_time_s) * 1000.0, 2)
            if isinstance(total_time_s, (int, float)) and total_time_s >= 0
            else None
        ),
        tokens_per_sec=tokens_per_sec,
    )


def _extract_safe_error_detail(response: httpx.Response) -> str:
    """Read a short human-readable error message from Groq without echoing headers/keys."""
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"]).strip()[:240]
            if isinstance(err, str) and err.strip():
                return err.strip()[:240]
    except Exception:
        pass
    return f"HTTP {response.status_code}"


def _build_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Build a Groq OpenAI-compatible payload tailored to the selected model family."""
    # Give reasoning models enough completion headroom so hidden thinking never truncates [S#] answers
    max_completion = max(int(max_output_tokens), 1024)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_completion_tokens": max_completion,
    }
    lower_model = model.lower()
    if "gpt-oss" in lower_model:
        payload["reasoning_effort"] = "low"
    elif lower_model.startswith("qwen/"):
        payload["reasoning_format"] = "parsed"
    return payload


class GroqClient:
    """Isolated async client for optional Groq Cloud inference."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "qwen/qwen3.8-27b",
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api.groq.com/openai/v1").rstrip("/")
        self.model = (model or "qwen/qwen3.8-27b").strip()
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.timeout = float(timeout)
        self.think = False
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        """True only when a non-empty server-side API key is configured."""
        return bool(self._api_key)

    async def chat(self, messages: list[dict[str, str]]) -> GenerationResult:
        """Send grounded chat messages to Groq and return a normalized `GenerationResult`."""
        if not self.is_configured:
            raise GroqNotConfiguredError(
                "Groq API key is not configured. Set GROQ_API_KEY in .env and restart the server."
            )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = _build_payload(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise GroqTimeoutError(
                f"Groq request timed out after {self.timeout:.0f}s."
            ) from exc
        except httpx.RequestError as exc:
            raise GroqUnavailableError(
                f"Could not reach Groq API ({type(exc).__name__}). Check your internet connection."
            ) from exc

        if response.status_code == 429:
            detail = _extract_safe_error_detail(response)
            raise GroqRateLimitError(f"Groq rate limit reached: {detail}")
        if response.status_code in (401, 403):
            raise GroqInvalidResponseError(
                "Groq rejected the API key (401/403). Check GROQ_API_KEY in .env."
            )
        if response.status_code >= 500:
            raise GroqUnavailableError(
                f"Groq service error ({response.status_code}). Try again or switch to Local Ollama."
            )
        if response.status_code >= 400:
            detail = _extract_safe_error_detail(response)
            raise GroqInvalidResponseError(f"Groq rejected request: {detail}")

        try:
            data = response.json()
        except ValueError as exc:
            raise GroqInvalidResponseError("Groq returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise GroqInvalidResponseError("Groq returned an unexpected response structure.")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GroqInvalidResponseError("Groq returned no completion choices.")

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        raw_text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw_text, str):
            raise GroqInvalidResponseError("Groq returned a missing or non-text message.")

        stripped_think = False
        cleaned = raw_text
        if _THINK_BLOCK_RE.search(cleaned):
            cleaned = _THINK_BLOCK_RE.sub("", cleaned)
            stripped_think = True
        cleaned = cleaned.strip()

        if not cleaned:
            raise GroqInvalidResponseError("Groq returned an empty answer.")

        return GenerationResult(
            text=cleaned,
            model=str(data.get("model") or self.model),
            think_enabled=False,
            metrics=_parse_groq_metrics(data),
            think_block_stripped=stripped_think,
        )
