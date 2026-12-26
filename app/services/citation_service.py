"""
Purpose: Backend-only citation extraction and validation service (Phase 5).

Why the backend validates citations (never trusting the LLM):
A small local model can occasionally invent `[S99]`, write the wrong PDF name,
or misremember a page number. This module extracts ONLY `[S1]`-style markers,
checks every marker against the current request's actual `evidence_map`, rejects
unknown/fabricated labels, deduplicates repeats, and resolves real `document_id`,
`filename`, `page_number`, `page_range`, and `chunk_id` strictly from backend data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.schemas import CitationItem
from app.services.context_builder import EvidenceItem

# Matches ASCII `[S1]`, `[s2]`, `[S1, S3]`, `[S1; S2]`, `[S1][S2]` AND
# fullwidth lenticular brackets `【S1】` sometimes emitted by reasoning models.
_BRACKET_BLOCK_RE = re.compile(r"[\[\u3010]([sS]\d+(?:\s*[,;]\s*[sS]\d+)*)[\]\u3011]")
_LABEL_RE = re.compile(r"[sS](\d+)")


@dataclass(frozen=True)
class CitationValidationResult:
    """Validated citations plus transparent warnings about invalid or missing labels."""

    valid_citations: list[CitationItem]
    invalid_labels: list[str]
    has_valid_citations: bool
    warnings: list[str] = field(default_factory=list)


def extract_citation_labels(answer_text: str) -> list[str]:
    """
    Extract normalized citation labels (`S1`, `S2`, ...) in order of appearance,
    deduplicated while preserving first appearance order.
    """
    if not answer_text:
        return []

    seen: set[str] = set()
    ordered: list[str] = []
    for block_match in _BRACKET_BLOCK_RE.finditer(answer_text):
        inner = block_match.group(1)
        for label_match in _LABEL_RE.finditer(inner):
            normalized = f"S{int(label_match.group(1))}"
            if normalized not in seen:
                seen.add(normalized)
                ordered.append(normalized)
    return ordered


def validate_and_resolve_citations(
    answer_text: str,
    evidence_map: dict[str, EvidenceItem],
    *,
    expect_citations: bool = True,
) -> CitationValidationResult:
    """
    Validate extracted labels against `evidence_map` and map valid ones strictly
    to trusted backend metadata (`document_id`, `filename`, `page_number`, `chunk_id`).
    """
    labels = extract_citation_labels(answer_text)
    valid: list[CitationItem] = []
    invalid: list[str] = []
    warnings: list[str] = []

    for label in labels:
        item = evidence_map.get(label)
        if item is None:
            invalid.append(label)
            continue
        valid.append(
            CitationItem(
                source_label=item.source_label,
                document_id=item.document_id,
                filename=item.filename,
                page_number=item.page_number,
                page_range=item.page_range,
                chunk_id=item.chunk_id,
                section_heading=item.section_heading,
            )
        )

    if invalid:
        warnings.append(
            f"Rejected invalid or unretrieved citation label(s) from model output: {', '.join(invalid)}."
        )
    if expect_citations and not valid:
        warnings.append(
            "Model answer did not include any valid source citations from the retrieved PDF evidence."
        )

    return CitationValidationResult(
        valid_citations=valid,
        invalid_labels=invalid,
        has_valid_citations=len(valid) > 0,
        warnings=warnings,
    )
