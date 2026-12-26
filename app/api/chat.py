"""
Purpose: FastAPI endpoints for Phase 5 grounded Q&A (`POST /api/chat/ask`,
`GET /api/chat/health`).

Reuses existing Phase 4 retrieval singletons via `get_retrieval_service()`.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.api.retrieval import get_retrieval_service
from app.config import settings
from app.schemas import ChatAnswerResponse, ChatAskRequest, ChatHealthResponse, ChatProviderOption
from app.services.answer_pipeline import AnswerPipeline
from app.services.conversation_service import (
    append_message,
    get_conversation_with_messages,
    get_effective_settings,
    record_request_metric,
)
from app.services.groq_client import (
    GROQ_ALLOWED_MODELS,
    GroqClient,
    GroqInvalidResponseError,
    GroqNotConfiguredError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUnavailableError,
)
from app.services.ollama_client import (
    GenerationTimeoutError,
    InvalidGenerationResponseError,
    ModelNotInstalledError,
    OllamaClient,
    OllamaUnavailableError,
)
from app.services.retrieval_service import RetrievalUnavailableError

logger = logging.getLogger("pagesage.api.chat")

router = APIRouter(prefix="/api/chat", tags=["chat"])

_ollama_client: OllamaClient | None = None
_answer_pipeline: AnswerPipeline | None = None


def get_ollama_client() -> OllamaClient:
    """Return process-wide local Ollama client singleton."""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.generation_model,
            temperature=settings.generation_temperature,
            num_ctx=settings.context_window,
            max_output_tokens=settings.max_output_tokens,
            timeout=settings.generation_timeout,
            think=settings.generation_think,
            keep_alive=settings.ollama_keep_alive,
        )
    return _ollama_client


def get_answer_pipeline() -> AnswerPipeline:
    """Return AnswerPipeline reusing Phase 4 retrieval + live runtime settings."""
    global _answer_pipeline
    eff = get_effective_settings(settings.db_path, settings)
    client = get_ollama_client()
    client.temperature = float(eff.get("generation_temperature", settings.generation_temperature))
    client.num_ctx = int(eff.get("context_window", settings.context_window))
    client.max_output_tokens = int(eff.get("max_output_tokens", settings.max_output_tokens))

    if _answer_pipeline is None:
        _answer_pipeline = AnswerPipeline(
            retrieval_service=get_retrieval_service(),
            ollama_client=client,
            context_window=client.num_ctx,
            max_output_tokens=client.max_output_tokens,
            max_concurrency=settings.generation_concurrency,
        )
    else:
        # Keep existing semaphore for concurrency safety while updating retrieval & limits
        _answer_pipeline.retrieval_service = get_retrieval_service()
        _answer_pipeline.ollama_client = client
        _answer_pipeline.context_window = client.num_ctx
        _answer_pipeline.max_output_tokens = client.max_output_tokens
    return _answer_pipeline


_GROQ_MODEL_LABELS: dict[str, str] = {
    "qwen/qwen3.8-27b": "Qwen 3.8 27B (Online · Best Accuracy)",
}

# Balanced for Groq's free-tier ITPM (7,000 input tok/min) while avoiding dropped chunks
_GROQ_CONTEXT_WINDOW = 4096


def get_allowed_groq_models() -> tuple[str, ...]:
    """Allowlist of selectable Groq models (always includes configured `GROQ_MODEL`)."""
    return tuple(dict.fromkeys([settings.groq_model, *GROQ_ALLOWED_MODELS]))


def get_groq_client(*, model: str) -> GroqClient:
    """Create a lightweight stateless Groq client using server-side `.env` credentials."""
    eff = get_effective_settings(settings.db_path, settings)
    return GroqClient(
        api_key=settings.groq_api_key,
        base_url=settings.groq_base_url,
        model=model,
        temperature=float(eff.get("generation_temperature", settings.generation_temperature)),
        max_output_tokens=int(eff.get("max_output_tokens", settings.max_output_tokens)),
        timeout=settings.groq_timeout,
    )


@router.post("/ask", response_model=ChatAnswerResponse)
async def ask_question(request: ChatAskRequest) -> ChatAnswerResponse:
    """Answer a PDF question using Phase 4 hybrid retrieval + selected LLM (Ollama or Groq)."""
    provider = (request.provider or "ollama").strip().lower()
    if provider not in {"ollama", "groq"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid provider. Choose 'ollama' (local) or 'groq' (cloud).",
        )

    llm_client = None
    if provider == "groq":
        allowed = get_allowed_groq_models()
        selected_model = (request.model or settings.groq_model).strip()
        if selected_model not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported Groq model '{selected_model}'. Allowed: {', '.join(allowed)}.",
            )
        llm_client = get_groq_client(model=selected_model)
        if not llm_client.is_configured:
            raise HTTPException(
                status_code=503,
                detail="Groq API key is not configured. Set GROQ_API_KEY in .env and restart the server.",
            )

    conv_id = request.conversation_id.strip() if request.conversation_id else None
    conversation_context: str | None = None
    if conv_id:
        existing = get_conversation_with_messages(settings.db_path, conv_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        prev_users = [
            m["content"].strip()
            for m in existing.get("messages", [])
            if m.get("role") == "user" and (m.get("content") or "").strip()
        ]
        if prev_users:
            conversation_context = prev_users[-1][:250]

    try:
        resp = await get_answer_pipeline().answer(
            query=request.query,
            document_ids=request.document_ids,
            subject=request.subject,
            top_k=request.top_k,
            conversation_context=conversation_context,
            provider=provider,
            llm_client=llm_client,
            context_window_override=_GROQ_CONTEXT_WINDOW if provider == "groq" else None,
        )
        # Record real measured timing for Stage 7.5 monitoring
        record_request_metric(
            settings.db_path,
            endpoint="/api/chat/ask",
            retrieval_mode=resp.retrieval.mode,
            reranked=False,
            retrieval_ms=resp.timings.retrieval_ms,
            context_ms=resp.timings.context_building_ms,
            generation_ms=resp.timings.generation_ms,
            total_ms=resp.timings.total_ms,
            status=resp.status,
        )
        # Persist both messages cleanly when inside a saved conversation
        if conv_id:
            append_message(
                settings.db_path,
                conversation_id=conv_id,
                role="user",
                content=request.query.strip(),
                status="success",
                document_ids=request.document_ids if request.document_ids is not None else [],
            )
            msg_id = append_message(
                settings.db_path,
                conversation_id=conv_id,
                role="assistant",
                content=resp.answer,
                status=resp.status,
                insufficient_evidence=resp.insufficient_evidence,
                citations=[c.model_dump() for c in resp.citations],
                invalid_citation_labels=list(resp.invalid_citation_labels),
                timings=resp.timings.model_dump(),
                retrieval=resp.retrieval.model_dump(),
                generation=resp.generation.model_dump(),
                warnings=list(resp.warnings),
            )
            resp = resp.model_copy(update={"conversation_id": conv_id, "message_id": msg_id})
        return resp
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (GenerationTimeoutError, GroqTimeoutError) as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except GroqRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (
        OllamaUnavailableError,
        ModelNotInstalledError,
        RetrievalUnavailableError,
        GroqNotConfiguredError,
        GroqUnavailableError,
    ) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (InvalidGenerationResponseError, GroqInvalidResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat ask failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Answer generation failed. Check server logs.") from exc


@router.get("/health", response_model=ChatHealthResponse)
async def chat_health() -> ChatHealthResponse:
    """Return real connectivity & readiness for Local Ollama and optional Groq (no secrets)."""
    health = await get_answer_pipeline().check_health()
    groq_ready = bool(settings.groq_api_key.strip())
    providers: list[ChatProviderOption] = [
        ChatProviderOption(
            id=f"ollama::{health.model_name}",
            provider="ollama",
            model=health.model_name,
            label=f"Local · {health.model_name} (Ollama)",
            is_cloud=False,
            available=bool(health.ollama_available and health.model_installed),
            note="" if (health.ollama_available and health.model_installed) else "Start Ollama / pull model",
        )
    ]
    for g_model in get_allowed_groq_models():
        short_label = _GROQ_MODEL_LABELS.get(g_model, g_model)
        providers.append(
            ChatProviderOption(
                id=f"groq::{g_model}",
                provider="groq",
                model=g_model,
                label=f"Cloud · {short_label} (Groq)",
                is_cloud=True,
                available=groq_ready,
                note="" if groq_ready else "Set GROQ_API_KEY in .env & restart",
            )
        )
    return health.model_copy(
        update={
            "default_provider": "ollama",
            "groq_configured": groq_ready,
            "groq_model": settings.groq_model,
            "providers": providers,
        }
    )
