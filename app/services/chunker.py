"""
Purpose: Structure-aware document chunker for PageSage AI (Phase 3).

Converts Phase 2 extracted document JSON (`data/processed/<doc_id>.json`) into
manageable, overlapping, metadata-rich `ChunkRecord` objects ready for
`Qwen/Qwen3-Embedding-0.6B` and persistent ChromaDB storage.

Why this exists:
Embedding an entire 100-page PDF as one vector destroys specific context.
Splitting into ~500-token chunks with ~75-token overlap lets semantic search
pinpoint the exact paragraph or table that answers a question while preserving
document IDs, filenames, headings, and exact PDF page numbers.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

from app.schemas import ChunkRecord

# Matches Markdown headings such as "# Title" or "### 2.1 Methods"
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")

# Matches structural major & sub-headings common in textbooks/notes PDFs
_MAJOR_HEADING_RE = re.compile(
    r"^\s*((?:Part|Unit|Chapter|Module|Section)\s+\d+(?:\.\d+)*\s*[:\-–—]\s*.{2,100})$",
    re.IGNORECASE,
)
_SUB_HEADING_RE = re.compile(
    r"^\s*((?:Example|Exercise|Problem|Program|Activity|Case\s+Study)\s+\d+(?:\.\d+)*\s*[:\-–—]\s*.{2,100})$",
    re.IGNORECASE,
)

# Heuristics distinguishing Python `# comment` lines inside code blocks from real Markdown H1 headings
_CODE_LINE_RE = re.compile(
    r"^\s*(?:import\s+|from\s+\w+\s+import|def\s+\w+\(|class\s+\w+|if\s+.+:|for\s+.+:|"
    r"with\s+.+:|while\s+.+:|return\b|st\.\w+|pd\.\w+|np\.\w+|plt\.\w+|print\(|[a-zA-Z_]\w*\s*=\s*.+)",
)

# Splits sentences conservatively while supporting Devanagari danda (।).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")

_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")

TokenCounter = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """
    Lightweight fallback token estimator when no model tokenizer is loaded.

    Approximation: ~1.3 tokens per whitespace word, or ~1 token per 4 chars
    for scripts with fewer spaces (takes the higher value to stay safe).
    """
    stripped = text.strip()
    if not stripped:
        return 0
    word_est = math.ceil(len(stripped.split()) * 1.3)
    char_est = math.ceil(len(stripped) / 4)
    return max(1, word_est, char_est)


def _is_likely_code_comment(lines: list[str], idx: int, heading_text: str) -> bool:
    """
    Return True when a `# ...` line looks like a Python code comment rather than
    a genuine Markdown section heading (prevents `# Expander – for optional info`
    from poisoning `section_heading` across pages!).
    """
    # Ignore decorative separator comments like `# ----------------` or `# ====`
    if not any(ch.isalnum() for ch in heading_text):
        return True
    # Deeply indented or inline code-y comment patterns
    if any(
        marker in heading_text
        for marker in ("– for ", "- for ", "– using ", "- using ", "st.", "df.", "plt.", "np.", "pd.", "TODO")
    ):
        return True
    # Check neighboring non-empty lines inside the same block
    for offset in (-1, 1, 2):
        neighbor_idx = idx + offset
        if 0 <= neighbor_idx < len(lines):
            neighbor = lines[neighbor_idx].strip()
            if neighbor and _CODE_LINE_RE.match(neighbor):
                return True
    return False


def _split_paragraphs(text: str) -> list[str]:
    """
    Split text into non-empty blocks separated by blank lines, ALSO starting a
    fresh block whenever a structural heading line (`Part N:`, `Example N:`,
    or a genuine Markdown heading) appears inside a block.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    raw_blocks = re.split(r"\n\s*\n+", normalized)
    result: list[str] = []
    for raw in raw_blocks:
        lines = raw.strip().split("\n")
        current: list[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            is_major = bool(_MAJOR_HEADING_RE.match(stripped))
            is_sub = bool(_SUB_HEADING_RE.match(stripped))
            is_md = False
            if not is_major and not is_sub and _HEADING_RE.match(stripped):
                h_text = _HEADING_RE.match(stripped).group(2).strip()
                is_md = not _is_likely_code_comment(lines, idx, h_text)
            if (is_major or is_sub or is_md) and current:
                result.append("\n".join(current).strip())
                current = [stripped]
            else:
                current.append(line)
        if current:
            result.append("\n".join(current).strip())
    return [b for b in result if b]


def _find_repeated_boilerplate_lines(pages: list[Any]) -> set[str]:
    """
    Detect exact header/footer lines repeated verbatim on >= 50% of pages
    (only for multi-page documents >= 4 pages so short docs are untouched).
    """
    valid_pages = [p for p in pages if isinstance(p, dict)]
    if len(valid_pages) < 4:
        return set()
    page_line_counts: dict[str, int] = {}
    for page in valid_pages:
        txt = _select_page_text(page)
        seen_on_page: set[str] = set()
        for raw_line in txt.splitlines():
            line = " ".join(raw_line.strip().split())
            if len(line) < 25:
                continue
            seen_on_page.add(line)
        for line in seen_on_page:
            page_line_counts[line] = page_line_counts.get(line, 0) + 1
    threshold = max(3, int(len(valid_pages) * 0.5))
    return {line for line, cnt in page_line_counts.items() if cnt >= threshold}


def _strip_boilerplate_lines(text: str, boilerplate: set[str]) -> str:
    """Remove detected document-level repeated header/footer lines cleanly."""
    if not boilerplate or not text:
        return text
    kept: list[str] = []
    for raw_line in text.splitlines():
        norm = " ".join(raw_line.strip().split())
        if norm in boilerplate:
            continue
        kept.append(raw_line)
    return "\n".join(kept).strip()


def _is_table_duplicated_in_prose(table_md: str, page_prose: str, boilerplate: set[str]) -> bool:
    """
    Prevent indexing the exact same table page TWICE (once as raw PyMuPDF text
    and once again as Markdown table rows!).

    Returns True only when the page prose already contains >= 75% of the table's
    unique meaningful tokens (>= 10 tokens). Standalone tables with unique content
    are always preserved.
    """
    if not page_prose or not table_md:
        return False
    cleaned_md = _strip_boilerplate_lines(table_md, boilerplate)
    # Remove markdown table separator/pipe formatting before tokenizing
    md_tokens = {
        tok.lower()
        for tok in _WORD_TOKEN_RE.findall(cleaned_md)
        if not set(tok) <= {"_"}
    }
    # Drop boilerplate tokens too
    bp_tokens = {t.lower() for line in boilerplate for t in _WORD_TOKEN_RE.findall(line)}
    md_tokens -= bp_tokens
    if len(md_tokens) < 10:
        return False
    prose_tokens = {tok.lower() for tok in _WORD_TOKEN_RE.findall(page_prose)}
    overlap = len(md_tokens & prose_tokens) / len(md_tokens)
    return overlap >= 0.75


def _format_heading(major: str, sub: str) -> str:
    """Combine major (`Part 2: ...`) and sub (`Example 6: ...`) cleanly."""
    if major and sub:
        return f"{major} > {sub}"
    return sub or major


def _build_context_prefix(filename: str, heading: str) -> str:
    """
    Build a concise contextual header prepended to chunks before embedding & BM25
    indexing (Contextual Retrieval pattern) so split code blocks still carry their
    parent `Document`, `Part`, and `Example` labels.
    """
    parts = [f"Document: {filename}"]
    if heading:
        parts.append(heading)
    return f"[{' | '.join(parts)}]\n"


def _split_long_block(
    block: str,
    max_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """
    Break an oversized paragraph into sentence-aligned pieces <= `max_tokens`.

    Falls back to word-level slicing only if a single sentence itself exceeds
    `max_tokens`, ensuring no chunk blows past the embedding model limit.
    """
    if count_tokens(block) <= max_tokens:
        return [block]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if len(sentences) <= 1:
        # Fallback: word-based split for one giant unbroken sentence/run-on block
        words = block.split()
        pieces: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join(current + [word])
            if current and count_tokens(candidate) > max_tokens:
                pieces.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            pieces.append(" ".join(current))
        return pieces

    pieces = []
    current_sentences: list[str] = []
    for sentence in sentences:
        if count_tokens(sentence) > max_tokens:
            if current_sentences:
                pieces.append(" ".join(current_sentences))
                current_sentences = []
            pieces.extend(_split_long_block(sentence, max_tokens, count_tokens))
            continue

        candidate = " ".join(current_sentences + [sentence])
        if current_sentences and count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current_sentences))
            current_sentences = [sentence]
        else:
            current_sentences.append(sentence)

    if current_sentences:
        pieces.append(" ".join(current_sentences))
    return pieces


def _tail_overlap(text: str, overlap_tokens: int, count_tokens: TokenCounter) -> str:
    """
    Take roughly the last `overlap_tokens` words from `text` to preserve context
    across adjacent chunk boundaries without cutting words in half.
    """
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    if not words:
        return ""

    selected: list[str] = []
    for word in reversed(words):
        candidate = " ".join([word] + selected)
        if selected and count_tokens(candidate) > overlap_tokens:
            break
        selected.insert(0, word)
    return " ".join(selected)


def _split_markdown_table(
    table_markdown: str,
    max_tokens: int,
    count_tokens: TokenCounter,
    section_heading: str = "",
) -> list[str]:
    """
    Keep a Markdown table intact if it fits inside `max_tokens`.

    If it is too large, split row-by-row while repeating the header row and
    separator row on every chunk so column/row relationships are never lost.
    """
    cleaned = table_markdown.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    prefix = f"Section: {section_heading}\n\n" if section_heading else ""
    full_text = f"{prefix}{cleaned}"
    if count_tokens(full_text) <= max_tokens:
        return [full_text]

    lines = [line for line in cleaned.split("\n") if line.strip()]
    # Standard Markdown table needs at least header + separator + 1 data row
    if len(lines) < 3 or "---" not in lines[1]:
        return _split_long_block(full_text, max_tokens, count_tokens)

    header = lines[0]
    separator = lines[1]
    data_rows = lines[2:]

    chunks: list[str] = []
    current_rows: list[str] = []
    for row in data_rows:
        candidate = f"{prefix}{header}\n{separator}\n" + "\n".join(current_rows + [row])
        if current_rows and count_tokens(candidate) > max_tokens:
            chunks.append(f"{prefix}{header}\n{separator}\n" + "\n".join(current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append(f"{prefix}{header}\n{separator}\n" + "\n".join(current_rows))
    return chunks


def _select_page_text(page: dict[str, Any]) -> str:
    """
    Prefer structured Markdown (`structured_content`), falling back safely to
    `cleaned_content` and then `raw_content` when earlier fields are empty.
    """
    for field in ("structured_content", "cleaned_content", "raw_content"):
        value = page.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _build_chunk_id(document_id: str, chunk_index: int) -> str:
    """Create a deterministic, human-readable chunk ID (1-indexed)."""
    return f"{document_id}_chunk_{chunk_index:04d}"


def chunk_document(
    document_data: dict[str, Any],
    *,
    target_tokens: int = 500,
    overlap_tokens: int = 75,
    min_tokens: int = 40,
    max_tokens: int = 650,
    token_counter: TokenCounter | None = None,
) -> list[ChunkRecord]:
    """
    Split a Phase 2 processed document dictionary into `ChunkRecord` objects.

    Parameters
    ----------
    document_data : dict
        Standardized JSON dict produced by Phase 2 (`document_id`,
        `original_filename`/`filename`, `metadata`, `pages`).
    target_tokens : int
        Preferred chunk size before starting a new chunk (default ~500).
    overlap_tokens : int
        Approximate trailing tokens carried into the next prose chunk (~75).
    min_tokens : int
        Small trailing fragments below this size merge with the previous prose
        chunk on the same page if the combined chunk fits in `max_tokens`.
    max_tokens : int
        Hard upper bound so chunks stay comfortably inside the model context.
    token_counter : callable, optional
        Optional real tokenizer function (`str -> int`). Falls back to
        `estimate_tokens` if omitted.

    Returns
    -------
    list[ChunkRecord]
        Ordered list of non-empty chunks preserving page numbers, headings,
        table headers, extraction methods, and document identity.
    """
    if not isinstance(document_data, dict):
        raise ValueError("document_data must be a dictionary.")

    document_id = str(document_data.get("document_id") or "").strip()
    if not document_id:
        raise ValueError("document_data is missing required 'document_id'.")

    filename = str(
        document_data.get("original_filename")
        or document_data.get("filename")
        or f"{document_id}.pdf"
    ).strip()

    metadata = document_data.get("metadata")
    subject = ""
    if isinstance(metadata, dict) and metadata.get("subject"):
        subject = str(metadata["subject"]).strip()

    pages = document_data.get("pages")
    if not isinstance(pages, list) or not pages:
        return []

    count_tokens = token_counter or estimate_tokens
    safe_target = max(32, int(target_tokens))
    safe_max = max(safe_target, int(max_tokens))
    safe_min = min(max(1, int(min_tokens)), safe_target)
    safe_overlap = min(max(0, int(overlap_tokens)), max(0, safe_target - 1))

    chunks: list[ChunkRecord] = []
    chunk_index = 1
    current_major_heading = ""
    current_sub_heading = ""
    boilerplate_lines = _find_repeated_boilerplate_lines(pages)

    def current_full_heading() -> str:
        return _format_heading(current_major_heading, current_sub_heading)

    def emit_chunk(
        text: str,
        *,
        page_number: int,
        heading: str,
        content_type: str,
        extraction_method: str,
        page_range: str | None = None,
        add_context_prefix: bool = True,
    ) -> None:
        nonlocal chunk_index
        cleaned = text.strip()
        if not cleaned:
            return
        final_text = cleaned
        if add_context_prefix:
            prefix = _build_context_prefix(filename, heading)
            # Only prepend if it keeps token_count within `safe_max`
            if count_tokens(prefix + cleaned) <= safe_max:
                final_text = prefix + cleaned
        chunks.append(
            ChunkRecord(
                chunk_id=_build_chunk_id(document_id, chunk_index),
                document_id=document_id,
                filename=filename,
                chunk_index=chunk_index,
                page_number=page_number,
                page_range=page_range or str(page_number),
                text=final_text,
                token_count=count_tokens(final_text),
                section_heading=heading,
                content_type=content_type,
                extraction_method=extraction_method,
                subject=subject,
            )
        )
        chunk_index += 1

    for page in pages:
        if not isinstance(page, dict):
            continue

        page_number = int(page.get("page_number") or 0)
        if page_number <= 0:
            raise ValueError(f"Invalid page_number ({page.get('page_number')!r}) in {document_id}.")

        extraction_method = str(page.get("extraction_method") or "unknown").strip()
        default_content_type = "ocr" if "tesseract" in extraction_method.lower() else "text"

        # 1) Emit structured prose blocks (preserving hierarchy, lists, code examples)
        raw_page_text = _select_page_text(page)
        page_text = _strip_boilerplate_lines(raw_page_text, boilerplate_lines)
        blocks = _split_paragraphs(page_text)

        buffer_parts: list[str] = []
        buffer_heading = current_full_heading()
        page_prose_start_idx = len(chunks)

        def flush_buffer(carry_overlap: bool) -> None:
            nonlocal buffer_parts, buffer_heading
            if not buffer_parts:
                return
            combined = "\n\n".join(buffer_parts).strip()
            if not combined:
                buffer_parts = []
                return

            emit_chunk(
                combined,
                page_number=page_number,
                heading=buffer_heading,
                content_type=default_content_type,
                extraction_method=extraction_method,
            )
            if carry_overlap and safe_overlap > 0:
                overlap_text = _tail_overlap(combined, safe_overlap, count_tokens)
                buffer_parts = [overlap_text] if overlap_text else []
            else:
                buffer_parts = []
            buffer_heading = current_full_heading()

        for block in blocks:
            block_lines = block.split("\n")
            first_line = block_lines[0].strip()
            major_match = _MAJOR_HEADING_RE.match(first_line)
            sub_match = _SUB_HEADING_RE.match(first_line) if not major_match else None
            heading_match = _HEADING_RE.match(first_line) if (not major_match and not sub_match) else None

            if major_match:
                if buffer_parts and count_tokens("\n\n".join(buffer_parts)) >= safe_min:
                    flush_buffer(carry_overlap=False)
                current_major_heading = major_match.group(1).strip()
                current_sub_heading = ""
                buffer_heading = current_full_heading()
            elif sub_match:
                if buffer_parts and count_tokens("\n\n".join(buffer_parts)) >= safe_min:
                    flush_buffer(carry_overlap=False)
                current_sub_heading = sub_match.group(1).strip()
                buffer_heading = current_full_heading()
            elif heading_match:
                new_heading = heading_match.group(2).strip()
                # Also peek at the NEXT block so a lone `# Main content – using columns`
                # comment above a blank line before `col1, col2 = st.columns(...)` is ignored!
                next_is_code = False
                b_idx = blocks.index(block) if block in blocks else -1
                if 0 <= b_idx + 1 < len(blocks):
                    next_first = blocks[b_idx + 1].split("\n", 1)[0].strip()
                    next_is_code = bool(_CODE_LINE_RE.match(next_first))
                if not next_is_code and not _is_likely_code_comment(block_lines, 0, new_heading):
                    if buffer_parts and count_tokens("\n\n".join(buffer_parts)) >= safe_min:
                        flush_buffer(carry_overlap=False)
                    # Reset sub-heading when a brand-new Markdown heading starts
                    current_major_heading = new_heading
                    current_sub_heading = ""
                    buffer_heading = current_full_heading()

            sub_blocks = _split_long_block(block, safe_max, count_tokens)
            for part in sub_blocks:
                candidate = "\n\n".join(buffer_parts + [part]) if buffer_parts else part
                if buffer_parts and count_tokens(candidate) > safe_target:
                    flush_buffer(carry_overlap=True)
                    # Guard against overlap + new part still exceeding safe_max
                    if buffer_parts and count_tokens("\n\n".join(buffer_parts + [part])) > safe_max:
                        buffer_parts = []
                buffer_parts.append(part)

        flush_buffer(carry_overlap=False)

        # Merge a tiny trailing prose chunk back into the previous chunk on the same page
        # if it stays inside `safe_max` (keeps meaningful short standalone pages intact).
        if len(chunks) - page_prose_start_idx >= 2:
            last_chunk = chunks[-1]
            prev_chunk = chunks[-2]
            if (
                last_chunk.token_count < safe_min
                and prev_chunk.page_number == last_chunk.page_number
                and prev_chunk.content_type == last_chunk.content_type
            ):
                merged_text = f"{prev_chunk.text}\n\n{last_chunk.text}"
                merged_tokens = count_tokens(merged_text)
                if merged_tokens <= safe_max:
                    chunks[-2] = prev_chunk.model_copy(
                        update={"text": merged_text, "token_count": merged_tokens}
                    )
                    chunks.pop()
                    chunk_index -= 1

        # 2) Emit structured tables separately ONLY when they are NOT already duplicated
        #    inside the page prose text (prevents 2× bloat like PB_Python 350 dup tables).
        tables = page.get("tables")
        active_heading = current_full_heading()
        if isinstance(tables, list):
            for table in tables:
                if not isinstance(table, dict):
                    continue
                table_md = str(table.get("markdown") or "").strip()
                if not table_md:
                    continue
                if _is_table_duplicated_in_prose(table_md, page_text, boilerplate_lines):
                    continue
                table_parts = _split_markdown_table(
                    table_md,
                    max_tokens=safe_max,
                    count_tokens=count_tokens,
                    section_heading=active_heading,
                )
                for part in table_parts:
                    emit_chunk(
                        part,
                        page_number=page_number,
                        heading=active_heading,
                        content_type="table",
                        extraction_method=str(table.get("extraction_method") or extraction_method),
                        add_context_prefix=False,  # `_split_markdown_table` already adds `Section:`
                    )

    return chunks
