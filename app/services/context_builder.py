"""
Purpose: Evidence / context preparation step between Phase 4 retrieval and
Phase 5 LLM generation.

Assigns temporary source labels (`S1`, `S2`, ...), deduplicates identical
retrieved texts safely, enforces a dynamic token budget derived from
`CONTEXT_WINDOW`, preserves exact PDF filenames & page numbers, and reports
transparently whenever chunks had to be dropped or deduplicated.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Sequence

from app.schemas import RetrievedChunk
from app.services.chunker import estimate_tokens

logger = logging.getLogger("pagesage.context_builder")

_WS_COLLAPSE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class EvidenceItem:
    """Single labeled evidence chunk passed to the LLM and retained for validation."""

    source_label: str  # e.g. "S1"
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    page_range: str
    section_heading: str
    text: str
    final_rank: int
    token_estimate: int


@dataclass(frozen=True)
class BuiltContext:
    """Result of packaging retrieved chunks within the model's context budget."""

    evidence_items: list[EvidenceItem]
    evidence_map: dict[str, EvidenceItem]
    formatted_evidence: str
    evidence_budget_tokens: int
    evidence_tokens_used: int
    dropped_count: int
    duplicates_skipped: int
    warnings: list[str] = field(default_factory=list)


def _normalize_for_dedup(text: str) -> str:
    """Normalize whitespace/casing ONLY for duplicate detection (never alters display text)."""
    return _WS_COLLAPSE_RE.sub(" ", text.strip().lower())


def _format_evidence_entry(item: EvidenceItem) -> str:
    """Format one labeled evidence block clearly for a small local LLM."""
    page_display = item.page_range if (item.page_range and item.page_range != str(item.page_number)) else str(item.page_number)
    lines = [
        f"[{item.source_label}]",
        f"Document: {item.filename}",
        f"Page: {page_display}",
    ]
    if item.section_heading:
        lines.append(f"Section: {item.section_heading}")
    lines.append("Content:")
    lines.append(item.text.strip())
    return "\n".join(lines)


def build_evidence_context(
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    question: str,
    system_prompt: str,
    context_window: int = 4096,
    max_output_tokens: int = 1024,
    safety_margin_tokens: int = 160,
) -> BuiltContext:
    """
    Package ranked chunks into a token-budgeted, source-labeled evidence block.

    Dynamic budget formula:
        evidence_budget = context_window - system_tokens - question_tokens
                          - max_output_tokens - safety_margin_tokens

    Prioritizes chunks in Phase 4 RRF rank order, skips exact duplicate text,
    keeps tables/paragraphs intact, and records honest warnings for any dropped items.
    """
    system_tokens = estimate_tokens(system_prompt)
    question_tokens = estimate_tokens(question)
    evidence_budget = max(
        0,
        int(context_window) - system_tokens - question_tokens - int(max_output_tokens) - int(safety_margin_tokens),
    )

    warnings: list[str] = []
    items: list[EvidenceItem] = []
    evidence_map: dict[str, EvidenceItem] = {}
    formatted_parts: list[str] = []
    seen_texts: set[str] = set()
    used_tokens = 0
    dropped = 0
    duplicates_skipped = 0

    for chunk in retrieved_chunks:
        text = (chunk.text or "").strip()
        if not text:
            continue

        norm_key = _normalize_for_dedup(text)
        if norm_key in seen_texts:
            duplicates_skipped += 1
            continue

        # Reserve temporary label tentatively so token estimate includes header overhead
        next_label = f"S{len(items) + 1}"
        candidate = EvidenceItem(
            source_label=next_label,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            page_range=chunk.page_range or str(chunk.page_number),
            section_heading=chunk.section_heading or "",
            text=text,
            final_rank=chunk.final_rank,
            token_estimate=0,
        )
        block = _format_evidence_entry(candidate)
        block_tokens = estimate_tokens(block)

        if used_tokens + block_tokens > evidence_budget:
            dropped += 1
            continue

        seen_texts.add(norm_key)
        final_item = EvidenceItem(
            source_label=next_label,
            chunk_id=candidate.chunk_id,
            document_id=candidate.document_id,
            filename=candidate.filename,
            page_number=candidate.page_number,
            page_range=candidate.page_range,
            section_heading=candidate.section_heading,
            text=candidate.text,
            final_rank=candidate.final_rank,
            token_estimate=block_tokens,
        )
        items.append(final_item)
        evidence_map[next_label] = final_item
        formatted_parts.append(block)
        used_tokens += block_tokens

    if duplicates_skipped > 0:
        warnings.append(f"Skipped {duplicates_skipped} duplicate retrieved chunk(s) to preserve context space.")
    if dropped > 0:
        warnings.append(
            f"Dropped {dropped} lower-ranked chunk(s) to stay within the {evidence_budget}-token evidence budget."
        )
        logger.info(
            "Context builder dropped %d chunk(s) (used %d/%d tokens).",
            dropped,
            used_tokens,
            evidence_budget,
        )

    formatted_evidence = "\n\n---\n\n".join(formatted_parts)
    return BuiltContext(
        evidence_items=items,
        evidence_map=evidence_map,
        formatted_evidence=formatted_evidence,
        evidence_budget_tokens=evidence_budget,
        evidence_tokens_used=used_tokens,
        dropped_count=dropped,
        duplicates_skipped=duplicates_skipped,
        warnings=warnings,
    )
