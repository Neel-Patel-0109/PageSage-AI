"""
Purpose: In-memory BM25 keyword retriever backed by persistent ChromaDB (Phase 4).

Design decisions:
1. Uses `rank_bm25.BM25Plus` over the EXACT same document chunks stored in
   ChromaDB (`pagesage_documents`) — no separate PDF corpus or duplicate DB.
2. No unsafe pickle persistence: rebuilt cleanly from ChromaDB on startup and
   refreshed atomically after ingestion/deletion.
3. Unicode-aware, non-destructive tokenizer preserves `C++`, `C#`, `HTTP/2`,
   `GPT-4`, `Python 3.11`, `100%`, `₹540`, Gujarati, and Hindi without ripping
   Indic combining marks (vowel signs) apart.
4. Thread-safe atomic snapshot swap: concurrent searches read a single immutable
   `_BM25Snapshot` reference and never observe a half-rebuilt index.
5. Filter-before-top-K: restricts eligible indices to the requested PDF(s)
   BEFORE ranking/truncating to `top_k`.
6. Single-process note: assumes local single-worker Uvicorn (`--workers 1`).
"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from app.services.rrf_fusion import RankedCandidate

logger = logging.getLogger("pagesage.bm25")

# Matches currency prefix (optional) + Unicode letters/digits/underscore/Indic marks
# + internal/trailing technical characters (+, #, /, -, ., %, _).
# NOTE: Indic combining marks (\u0900-\u097f Devanagari, \u0a80-\u0aff Gujarati, etc.)
# MUST be included so words like "ગુજરાતી" and "हिंदी" stay whole tokens!
_TOKEN_RE = re.compile(
    r"[₹$€£]?(?:[\w\u0900-\u0dff]+(?:[+#/._-][\w\u0900-\u0dff+#]*)*)(?:%|\+{1,2}|#)?",
    re.UNICODE,
)

# Strip stray trailing punctuation that shouldn't split identical terms
_TRIM_EDGE_CHARS = ".,;:/-_"

# Matches dotted alphabetic abbreviations/attributes such as "sr.no", "e.g", "st.sidebar"
# (does NOT match versions like "3.11" or code/IDs with digits or symbols).
_DOTTED_ABBREV_RE = re.compile(r"^[a-z]+(?:\.[a-z]+)+$")

# Conversational filler words removed ONLY from BM25 user queries (never from corpus!).
# Stops words like "give", "me", "about", "in" from boosting unrelated table chunks.
_QUERY_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "into", "about",
    "me", "my", "you", "your", "this", "that", "these", "those", "it", "its",
    "and", "or", "but", "as", "do", "does", "did", "can", "could", "would",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "give", "tell", "show", "please", "find", "get", "explain", "describe", "list",
})

# Bonus added to BM25Plus score for each exact consecutive query bigram found in a chunk
# (e.g. ("example", "6") or ("part", "2")).
_EXACT_BIGRAM_BONUS = 12.0


def _filter_query_stopwords(tokens: list[str]) -> list[str]:
    """Drop conversational filler words from query tokens, keeping original if all are stopwords."""
    filtered = [t for t in tokens if t not in _QUERY_STOPWORDS]
    return filtered if filtered else tokens


def _make_bigrams(tokens: Sequence[str]) -> frozenset[tuple[str, str]]:
    """Build adjacent token pairs for fast O(1) exact-phrase matching."""
    if len(tokens) < 2:
        return frozenset()
    return frozenset((tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def tokenize_text(text: str) -> list[str]:
    """
    Unicode-aware, non-destructive tokenizer shared by BOTH corpus indexing and
    incoming user queries.

    Examples preserved cleanly:
      "C++ and C# on HTTP/2" -> ["c++", "and", "c#", "on", "http/2"]
      "GPT-4 & Python 3.11"  -> ["gpt-4", "python", "3.11"]
      "Fee ₹540 (100%)"      -> ["fee", "₹540", "100%"]
      "ગુજરાતી અને हिंदी"     -> ["ગુજરાતી", "અને", "हिंदी"]
      "sr.no. 20"            -> ["sr.no", "sr", "no", "20"]
      "st.sidebar"           -> ["st.sidebar", "st", "sidebar"]
    """
    if not isinstance(text, str) or not text.strip():
        return []

    normalized = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalized):
        tok = match.group(0).strip(_TRIM_EDGE_CHARS)
        # Drop standalone currency/symbol noise while keeping real terms & short codes (e.g. "c", "ai", "404")
        if not tok:
            continue
        if len(tok) == 1 and tok in {"₹", "$", "€", "£", "%", "+", "#"}:
            continue
        tokens.append(tok)
        # Emit dot-split sub-parts for purely alphabetic dotted tokens (e.g. sr.no -> sr, no; st.sidebar -> st, sidebar)
        if _DOTTED_ABBREV_RE.fullmatch(tok):
            for part in tok.split("."):
                if part and part != tok:
                    tokens.append(part)
    return tokens


def _expand_query_compounds(tokens: list[str], vocab: dict[str, Any] | None = None) -> list[str]:
    """
    Query-side only: join adjacent alphabetic words into compound tokens when
    present in the corpus vocabulary (e.g. ["side", "bar"] -> adds "sidebar").

    Zero corpus bloat and zero false-positive noise for absent compounds.
    """
    if len(tokens) < 2:
        return tokens
    expanded = list(tokens)
    seen = set(tokens)
    for left, right in zip(tokens, tokens[1:]):
        if len(left) >= 2 and len(right) >= 2 and left.isalpha() and right.isalpha():
            compound = f"{left}{right}"
            if compound in seen:
                continue
            if vocab is None or compound in vocab:
                expanded.append(compound)
                seen.add(compound)
    return expanded


@dataclass(frozen=True)
class _BM25Entry:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_number: int
    page_range: str
    chunk_index: int
    section_heading: str
    content_type: str
    extraction_method: str
    subject: str
    embedding_model: str | None


@dataclass(frozen=True)
class _BM25Snapshot:
    bm25: Any  # BM25Plus | None
    entries: tuple[_BM25Entry, ...]
    tokenized_corpus: tuple[tuple[str, ...], ...]
    token_sets: tuple[frozenset[str], ...]
    bigram_sets: tuple[frozenset[tuple[str, str]], ...]
    document_ids: frozenset[str]
    last_refreshed_at: str | None


class BM25RetrieverError(RuntimeError):
    """Raised when BM25 index construction or dependency import fails."""


class BM25Retriever:
    """Thread-safe in-memory BM25 keyword retriever built from ChromaDB chunks."""

    def __init__(self, *, batch_size: int = 200) -> None:
        self.batch_size = max(10, int(batch_size))
        self._lock = threading.RLock()
        self._snapshot = _BM25Snapshot(
            bm25=None,
            entries=(),
            tokenized_corpus=(),
            token_sets=(),
            bigram_sets=(),
            document_ids=frozenset(),
            last_refreshed_at=None,
        )
        self._is_initialized = False

    @property
    def is_ready(self) -> bool:
        return self._is_initialized

    @property
    def chunk_count(self) -> int:
        return len(self._snapshot.entries)

    def get_health(self) -> dict[str, Any]:
        snap = self._snapshot
        return {
            "ready": self._is_initialized,
            "chunk_count": len(snap.entries),
            "document_count": len(snap.document_ids),
            "document_ids": sorted(snap.document_ids),
            "last_refreshed_at": snap.last_refreshed_at,
        }

    def _build_snapshot(
        self,
        entries: list[_BM25Entry],
        tokenized: list[list[str]],
    ) -> _BM25Snapshot:
        """
        Build a complete immutable snapshot using `BM25Plus`.

        Why `BM25Plus` instead of `BM25Okapi`?
        In `BM25Okapi`, when a corpus is very small (e.g. 1 chunk left after
        deleting other PDFs) or a term appears in >50% of chunks, its IDF turns
        negative — hiding exact matches! `BM25Plus` uses positive `log((N+1)/df)`
        IDF (like Lucene BM25), and `search()` checks real token overlap so
        non-matching chunks never appear.
        """
        try:
            from rank_bm25 import BM25Plus  # type: ignore
        except Exception as exc:
            raise BM25RetrieverError(
                f"rank-bm25 is not installed or failed to import ({type(exc).__name__})."
            ) from exc

        bm25_obj = BM25Plus(tokenized) if entries else None
        return _BM25Snapshot(
            bm25=bm25_obj,
            entries=tuple(entries),
            tokenized_corpus=tuple(tuple(t) for t in tokenized),
            token_sets=tuple(frozenset(t) for t in tokenized),
            bigram_sets=tuple(_make_bigrams(t) for t in tokenized),
            document_ids=frozenset(e.document_id for e in entries),
            last_refreshed_at=_utc_now_iso(),
        )

    def rebuild_from_records(self, records: Sequence[dict[str, Any]]) -> int:
        """
        Build the BM25 index atomically from chunk dicts (`chunk_id`, `text`, `metadata`).

        Excludes empty/incomplete records safely and swaps `self._snapshot` in one
        atomic assignment so concurrent readers never see partial state.
        """
        entries: list[_BM25Entry] = []
        tokenized: list[list[str]] = []

        for rec in records:
            if not isinstance(rec, dict):
                continue
            chunk_id = str(rec.get("chunk_id") or "").strip()
            text = str(rec.get("text") or "")
            meta = rec.get("metadata")
            if not chunk_id or not text.strip() or not isinstance(meta, dict):
                continue
            doc_id = str(meta.get("document_id") or "").strip()
            if not doc_id:
                continue

            tokens = tokenize_text(text)
            if not tokens:
                continue

            page_number = int(meta.get("page_number") or 0)
            entries.append(
                _BM25Entry(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    filename=str(meta.get("filename") or f"{doc_id}.pdf"),
                    text=text,
                    page_number=page_number,
                    page_range=str(meta.get("page_range") or str(page_number)),
                    chunk_index=int(meta.get("chunk_index") or 0),
                    section_heading=str(meta.get("section_heading") or ""),
                    content_type=str(meta.get("content_type") or "text"),
                    extraction_method=str(meta.get("extraction_method") or "unknown"),
                    subject=str(meta.get("subject") or ""),
                    embedding_model=str(meta["embedding_model"]) if meta.get("embedding_model") else None,
                )
            )
            tokenized.append(tokens)

        new_snapshot = self._build_snapshot(entries, tokenized)
        with self._lock:
            self._snapshot = new_snapshot
            self._is_initialized = True
        logger.info(
            "BM25 index rebuilt: %d chunk(s) across %d document(s).",
            len(new_snapshot.entries),
            len(new_snapshot.document_ids),
        )
        return len(new_snapshot.entries)

    def rebuild_from_vector_store(
        self,
        vector_store: Any,
        *,
        eligible_document_ids: Sequence[str] | None = None,
    ) -> int:
        """
        Read stored chunks from persistent ChromaDB in batches and rebuild BM25.

        Passing `eligible_document_ids` ensures only `'completed'` documents
        enter the keyword index.
        """
        if eligible_document_ids is not None and len(eligible_document_ids) == 0:
            return self.rebuild_from_records([])

        records = vector_store.iter_all_chunks(
            batch_size=self.batch_size,
            document_ids=eligible_document_ids,
        )
        return self.rebuild_from_records(records)

    def remove_document(self, document_id: str) -> int:
        """Atomically remove all BM25 entries belonging to `document_id`."""
        target = str(document_id or "").strip()
        if not target:
            return 0

        with self._lock:
            snap = self._snapshot
            kept_entries: list[_BM25Entry] = []
            kept_tokens: list[list[str]] = []
            removed = 0
            for entry, toks in zip(snap.entries, snap.tokenized_corpus):
                if entry.document_id == target:
                    removed += 1
                    continue
                kept_entries.append(entry)
                kept_tokens.append(list(toks))

            if removed == 0:
                return 0
            self._snapshot = self._build_snapshot(kept_entries, kept_tokens)
            self._is_initialized = True
            return removed

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[str] | None = None,
        subject: str | None = None,
    ) -> list[RankedCandidate]:
        """
        Rank eligible chunks against `query` using BM25Plus.

        Critical behavior: Filters eligible chunks FIRST (by `document_ids` and
        optional `subject`) before picking the top `top_k` results, so searching
        one small PDF inside a large collection still returns its best matches.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        raw_query_tokens = tokenize_text(query)
        if not raw_query_tokens:
            return []

        snap = self._snapshot  # atomic snapshot read
        if not self._is_initialized or snap.bm25 is None or not snap.entries:
            return []

        # Strip conversational filler words on the query side only, then expand valid compounds
        query_tokens = _filter_query_stopwords(raw_query_tokens)
        query_tokens = _expand_query_compounds(
            query_tokens,
            vocab=getattr(snap.bm25, "idf", None),
        )
        query_bigrams = _make_bigrams(query_tokens)

        allowed_docs: set[str] | None = None
        if document_ids is not None:
            allowed_docs = {str(d).strip() for d in document_ids if str(d).strip()}
            if not allowed_docs:
                return []

        subject_filter = subject.strip().lower() if (subject and subject.strip()) else None

        query_set = frozenset(query_tokens)

        # Gather eligible indices WITH at least one real query-token match BEFORE top-K.
        # This guarantees BM25Plus's lower-bound delta never returns unrelated chunks.
        eligible_indices: list[int] = []
        for idx, entry in enumerate(snap.entries):
            if allowed_docs is not None and entry.document_id not in allowed_docs:
                continue
            if subject_filter is not None and entry.subject.strip().lower() != subject_filter:
                continue
            if snap.token_sets[idx].isdisjoint(query_set):
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return []

        all_scores = snap.bm25.get_scores(query_tokens)

        scored: list[tuple[float, str, _BM25Entry]] = []
        for idx in eligible_indices:
            score = float(all_scores[idx])
            if query_bigrams:
                phrase_hits = len(query_bigrams & snap.bigram_sets[idx])
                if phrase_hits > 0:
                    score += phrase_hits * _EXACT_BIGRAM_BONUS
            if score > 0.0:
                entry = snap.entries[idx]
                scored.append((score, entry.chunk_id, entry))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_items = scored[:top_k]

        results: list[RankedCandidate] = []
        for rank, (score, _cid, entry) in enumerate(top_items, start=1):
            results.append(
                RankedCandidate(
                    chunk_id=entry.chunk_id,
                    document_id=entry.document_id,
                    filename=entry.filename,
                    text=entry.text,
                    page_number=entry.page_number,
                    page_range=entry.page_range,
                    chunk_index=entry.chunk_index,
                    section_heading=entry.section_heading,
                    content_type=entry.content_type,
                    extraction_method=entry.extraction_method,
                    subject=entry.subject,
                    embedding_model=entry.embedding_model,
                    rank=rank,
                    raw_score=round(score, 6),
                )
            )
        return results
