"""
Purpose: Complete Phase 5 grounded answer-generation pipeline.

Connects:
  1. Existing Phase 4 `RetrievalService` (via `asyncio.to_thread` so CPU
     embedding does not block FastAPI's async event loop).
  2. Empty-evidence short-circuit (skips Ollama completely when nothing usable
     was retrieved — honest `insufficient_evidence` response).
  3. `context_builder.py` (dynamic token budget, `S1`/`S2` labels, dedup).
  4. `prompt_builder.py` (grounded rules + `<evidence>` untrusted-data framing).
  5. Concurrency-guarded `OllamaClient` (`asyncio.Semaphore(1)` for 16 GB RAM).
  6. `citation_service.py` (backend-only validation & trusted metadata lookup).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Sequence

from app.schemas import (
    ChatAnswerResponse,
    ChatHealthResponse,
    ChatTimings,
    GenerationSummary,
    RetrievalSummary,
)
from app.services.citation_service import validate_and_resolve_citations
from app.services.context_builder import build_evidence_context
from app.services.ollama_client import OllamaClient
from app.services.prompt_builder import GROUNDED_SYSTEM_PROMPT, build_chat_messages
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger("pagesage.answer_pipeline")

_ABSTENTION_PATTERNS = re.compile(
    r"(could not find|could not be found|cannot find|cannot be found|can not be found|"
    r"unable to find|not found in|not mentioned in|not provided in|"
    r"not available in|not covered in|insufficient information|insufficient evidence|"
    r"no information about|does not contain information)",
    re.IGNORECASE,
)


_FOLLOWUP_CUE_RE = re.compile(
    r"\b(this|that|it|its|same|above|previous|more|example\s*\d+|code\s+of|answer\s+of|explain\s+more|part\s*\d+)\b",
    re.IGNORECASE,
)


def _build_retrieval_query(clean_query: str, conversation_context: str | None) -> str:
    """
    Enrich short or reference-heavy follow-up queries with the previous user
    question for RETRIEVAL only (zero extra LLM calls, 0 MB RAM).

    The original `clean_query` is still passed unchanged to the LLM prompt so
    the model answers the user's current question cleanly.
    """
    ctx = (conversation_context or "").strip()[:250]
    if not ctx:
        return clean_query
    if _FOLLOWUP_CUE_RE.search(clean_query) or len(clean_query.split()) <= 7:
        return f"{clean_query} {ctx}"
    return clean_query


def _looks_like_abstention(answer_text: str) -> bool:
    """
    Detect whether the model honestly stated the answer is missing from evidence.

    Note: This is a lightweight heuristic to avoid complaining about missing
    citations on an honest abstention — it is NOT treated as proof of accuracy.
    """
    return bool(answer_text and _ABSTENTION_PATTERNS.search(answer_text))


class AnswerPipeline:
    """Orchestrates Retrieval -> Context -> Prompt -> Ollama -> Citation Validation."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        ollama_client: OllamaClient,
        context_window: int = 4096,
        max_output_tokens: int = 1024,
        max_concurrency: int = 1,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.ollama_client = ollama_client
        self.context_window = int(context_window)
        self.max_output_tokens = int(max_output_tokens)
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def answer(
        self,
        *,
        query: str,
        document_ids: Sequence[str] | None = None,
        subject: str | None = None,
        top_k: int | None = None,
        conversation_context: str | None = None,
        provider: str = "ollama",
        llm_client: Any | None = None,
        context_window_override: int | None = None,
    ) -> ChatAnswerResponse:
        """Run the full grounded Q&A pipeline and return validated citations + real timings."""
        t_total_start = time.perf_counter()
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")

        active_client = llm_client if llm_client is not None else self.ollama_client
        active_provider = (provider or "ollama").strip().lower() or "ollama"
        effective_ctx_window = int(context_window_override) if context_window_override else self.context_window
        retrieval_query = _build_retrieval_query(clean_query, conversation_context)

        # Step 1: Reuse existing Phase 4 hybrid retrieval (non-blocking worker thread)
        t_ret_start = time.perf_counter()
        retrieval_res = await asyncio.to_thread(
            self.retrieval_service.search,
            query=retrieval_query,
            document_ids=document_ids,
            subject=subject,
            top_k=top_k,
        )
        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)
        warnings = list(retrieval_res.warnings)

        # Short-circuit: never ask the LLM to guess when zero chunks were retrieved
        if not retrieval_res.results:
            if retrieval_res.result_counts.eligible_documents == 0:
                abstain_msg = (
                    "No completed (embedded) PDF documents are available to search yet. "
                    "Please upload and embed a PDF first."
                )
            else:
                abstain_msg = (
                    "I could not find relevant information for this question in the "
                    "uploaded documents."
                )
            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            return ChatAnswerResponse(
                answer=abstain_msg,
                status="insufficient_evidence",
                insufficient_evidence=True,
                citations=[],
                invalid_citation_labels=[],
                retrieval=RetrievalSummary(
                    mode=retrieval_res.retrieval_mode,
                    degraded=retrieval_res.degraded,
                    results_count=0,
                    evidence_used=0,
                    evidence_dropped=0,
                    evidence_duplicates_skipped=0,
                ),
                generation=GenerationSummary(
                    provider=active_provider,
                    model=active_client.model,
                    think_enabled=bool(getattr(active_client, "think", False)),
                    ollama_metrics=None,
                ),
                timings=ChatTimings(
                    retrieval_ms=retrieval_ms,
                    context_building_ms=0.0,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                warnings=warnings,
            )

        # Step 2: Token-budgeted, source-labeled evidence construction
        t_ctx_start = time.perf_counter()
        ctx = build_evidence_context(
            retrieval_res.results,
            question=clean_query,
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            context_window=effective_ctx_window,
            max_output_tokens=self.max_output_tokens,
        )
        context_ms = round((time.perf_counter() - t_ctx_start) * 1000, 2)
        warnings.extend(ctx.warnings)

        if not ctx.evidence_items:
            total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
            return ChatAnswerResponse(
                answer="Retrieved evidence could not fit inside the configured context window.",
                status="insufficient_evidence",
                insufficient_evidence=True,
                citations=[],
                invalid_citation_labels=[],
                retrieval=RetrievalSummary(
                    mode=retrieval_res.retrieval_mode,
                    degraded=retrieval_res.degraded,
                    results_count=len(retrieval_res.results),
                    evidence_used=0,
                    evidence_dropped=ctx.dropped_count,
                    evidence_duplicates_skipped=ctx.duplicates_skipped,
                ),
                generation=GenerationSummary(
                    provider=active_provider,
                    model=active_client.model,
                    think_enabled=bool(getattr(active_client, "think", False)),
                    ollama_metrics=None,
                ),
                timings=ChatTimings(
                    retrieval_ms=retrieval_ms,
                    context_building_ms=context_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                warnings=warnings,
            )

        # Step 3: Grounded prompt construction (`<evidence>` untrusted data delimiters)
        messages = build_chat_messages(clean_query, ctx.formatted_evidence)

        # Step 4: Generation (local CPU Ollama is semaphore-guarded; cloud Groq runs directly)
        t_gen_start = time.perf_counter()
        if active_provider == "ollama":
            async with self._semaphore:
                gen_result = await active_client.chat(messages)
        else:
            gen_result = await active_client.chat(messages)
        generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 2)

        if gen_result.think_block_stripped:
            warnings.append("Stripped internal <think> block from model output.")

        # Step 5: Honest abstention & backend-only citation validation
        abstained = _looks_like_abstention(gen_result.text)
        cite_res = validate_and_resolve_citations(
            gen_result.text,
            ctx.evidence_map,
            expect_citations=not abstained,
        )
        warnings.extend(cite_res.warnings)

        # Pure abstention: either no valid citations, OR a short standalone
        # "could not be found" response even if a small LLM appended [S1].
        plain_len = len(re.sub(r"[\[\u3010][sS]\d+(?:\s*[,;]\s*[sS]\d+)*[\]\u3011]", "", gen_result.text).strip())
        is_pure_abstention = abstained and (not cite_res.has_valid_citations or plain_len <= 110)
        final_citations = [] if is_pure_abstention else cite_res.valid_citations
        status = "insufficient_evidence" if is_pure_abstention else "success"

        total_ms = round((time.perf_counter() - t_total_start) * 1000, 2)
        return ChatAnswerResponse(
            answer=gen_result.text,
            status=status,
            insufficient_evidence=is_pure_abstention,
            citations=final_citations,
            invalid_citation_labels=cite_res.invalid_labels,
            retrieval=RetrievalSummary(
                mode=retrieval_res.retrieval_mode,
                degraded=retrieval_res.degraded,
                results_count=len(retrieval_res.results),
                evidence_used=len(ctx.evidence_items),
                evidence_dropped=ctx.dropped_count,
                evidence_duplicates_skipped=ctx.duplicates_skipped,
            ),
            generation=GenerationSummary(
                provider=active_provider,
                model=gen_result.model,
                think_enabled=gen_result.think_enabled,
                ollama_metrics=gen_result.metrics,
            ),
            timings=ChatTimings(
                retrieval_ms=retrieval_ms,
                context_building_ms=context_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
            ),
            warnings=warnings,
        )

    async def check_health(self) -> ChatHealthResponse:
        """Return real local Ollama connectivity and model availability status."""
        info = await self.ollama_client.check_health()
        warnings = [info["warning"]] if info.get("warning") else []
        return ChatHealthResponse(
            ollama_available=bool(info["ollama_available"]),
            model_name=self.ollama_client.model,
            model_installed=bool(info["model_installed"]),
            installed_models=list(info.get("installed_models") or []),
            think_enabled=self.ollama_client.think,
            context_window=self.context_window,
            warnings=warnings,
        )
