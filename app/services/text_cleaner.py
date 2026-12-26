"""
Purpose: Conservative text cleaning and repeated header/footer flagging.

Design rules:
- Preserve numbers, dates, currency, percentages, headings, list numbering,
  mathematical symbols, and multilingual Unicode characters (Gujarati, Hindi, etc.).
- Remove only unambiguous extraction noise (null bytes, normalized CRLF,
  excessive horizontal spaces, runaway blank lines).
- Never silently delete meaningful content; repeated headers/footers are
  flagged transparently rather than blind-deleted.
"""

from __future__ import annotations

import re
from collections import Counter

_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")


def clean_text_conservatively(raw_text: str) -> str:
    """Clean extraction noise without altering meaning, symbols, or Unicode."""
    if not raw_text:
        return ""

    text = raw_text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        normalized = _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(normalized)

    joined = "\n".join(cleaned_lines)
    joined = _MULTI_BLANK_RE.sub("\n\n", joined).strip()
    return joined


def detect_repeated_headers_footers(pages_text: list[str], *, min_pages: int = 3) -> list[str]:
    """
    Identify short lines appearing verbatim at the top/bottom of >=60% of pages.

    Returns flagged candidates for transparency (does not delete meaningful text).
    """
    if len(pages_text) < min_pages:
        return []

    boundary_counts: Counter[str] = Counter()
    for text in pages_text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            continue
        candidates = set(lines[:2] + lines[-2:])
        for line in candidates:
            if 3 <= len(line) <= 90:
                boundary_counts[line] += 1

    threshold = max(min_pages, int(len(pages_text) * 0.6))
    return sorted(line for line, count in boundary_counts.items() if count >= threshold)
