"""
Purpose: Optional CPU-first reranker wrapper for `Qwen/Qwen3-Reranker-0.6B`
(Phase 6, Step 6.4).

Why this module exists:
1. Optional & disabled by default (`RERANKER_ENABLED=false`) — Step 6.3 measured
   ~1.4-2.6 s per candidate and +2.34 GB RSS on this CPU laptop.
2. Lazy-loads `sentence_transformers.CrossEncoder` ONCE under a thread lock
   (never at FastAPI startup, never per request).
3. Explicitly loads with `torch.float32` on CPU to avoid the slow `bfloat16`
   CPU stall discovered in Step 6.2.
4. Scores candidates in small configurable batches with elapsed-time timeout
   checks so slow requests fail cleanly back to the original RRF ranking.
5. Preserves ALL original chunk metadata (`chunk_id`, `document_id`, `filename`,
   `page_number`, `dense_rank`, `bm25_rank`, `rrf_score`) — NEVER mutates text
   or invents/discards document references.
6. Outputs raw logit differences (`yes` - `no`), NOT calibrated probabilities.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from app.schemas import RetrievedChunk

logger = logging.getLogger("pagesage.reranker")


class RerankerError(RuntimeError):
    """Base exception for reranker loading, scoring, or validation failures."""


class RerankerTimeoutError(RerankerError):
    """Raised when CPU reranking exceeds the configured timeout budget."""


@dataclass(frozen=True)
class RerankResult:
    """Reranked chunks paired with honest timing and candidate count metadata."""

    chunks: list[RetrievedChunk]
    reranking_ms: float
    candidates_scored: int
    model_name: str


class RerankerService:
    """Thread-safe, lazy-loaded wrapper around CrossEncoder reranking on CPU."""

    def __init__(
        self,
        *,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str = "cpu",
        batch_size: int = 2,
        max_length: int = 1024,
        timeout_seconds: float = 120.0,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.model_name = (model_name or "Qwen/Qwen3-Reranker-0.6B").strip()
        self.device = (device or "cpu").strip().lower()
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(128, int(max_length))
        self.timeout_seconds = max(1.0, float(timeout_seconds))

        # Optional loader injection allows deterministic offline unit tests.
        self._model_loader = model_loader
        self._model: Any = None
        self._lock = threading.Lock()
        self.last_load_duration_ms: int | None = None

    @property
    def is_loaded(self) -> bool:
        """True if the reranker model is currently resident in RAM."""
        return self._model is not None

    def get_config_summary(self) -> dict[str, Any]:
        """Return safe configuration metadata (no filesystem paths or secrets)."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "timeout_seconds": self.timeout_seconds,
            "is_loaded": self.is_loaded,
            "last_load_duration_ms": self.last_load_duration_ms,
        }

    def _default_loader(self) -> Any:
        """Load `Qwen/Qwen3-Reranker-0.6B` with CrossEncoder on CPU (float32)."""
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except Exception as exc:
            raise RerankerError(
                f"sentence-transformers CrossEncoder is unavailable ({type(exc).__name__})."
            ) from exc

        model_kwargs: dict[str, Any] = {}
        if self.device == "cpu":
            import torch

            model_kwargs["dtype"] = torch.float32

        logger.info(
            "Loading reranker model '%s' on device='%s' (max_length=%d)...",
            self.model_name,
            self.device,
            self.max_length,
        )
        return CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
            model_kwargs=model_kwargs,
        )

    def load(self) -> Any:
        """Lazy-load the reranker model once under a lock."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            started = time.perf_counter()
            try:
                loader = self._model_loader or self._default_loader
                model = loader()
                self._model = model
                self.last_load_duration_ms = int((time.perf_counter() - started) * 1000)
                logger.info(
                    "Reranker model '%s' loaded in %d ms.",
                    self.model_name,
                    self.last_load_duration_ms,
                )
                return self._model
            except RerankerError:
                raise
            except Exception as exc:
                raise RerankerError(
                    f"Failed to load reranker '{self.model_name}': {type(exc).__name__}: {exc}"
                ) from exc

    def unload(self) -> None:
        """
        Release Python model references and trigger garbage collection.

        Note (measured in Step 6.3 on Windows): PyTorch's CPU allocator may
        retain freed memory arenas in-process rather than returning all RSS to
        the OS immediately.
        """
        with self._lock:
            if self._model is None:
                return
            self._model = None
        gc.collect()
        logger.info("Reranker model reference released.")

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        """
        Rerank hybrid candidate chunks by raw logit score while preserving all
        original source metadata and deterministic tie-breaking.

        Tie-breaker: `(-reranker_score, original_rrf_rank, chunk_id)`.
        """
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1.")

        # Deduplicate defensively by chunk_id while keeping original RRF order
        unique: list[RetrievedChunk] = []
        seen: set[str] = set()
        for idx, cand in enumerate(candidates, start=1):
            cid = str(cand.chunk_id or "").strip()
            if not cid or cid in seen:
                continue
            seen.add(cid)
            orig_rrf_rank = cand.rrf_rank if cand.rrf_rank is not None else cand.final_rank or idx
            unique.append(cand.model_copy(update={"rrf_rank": orig_rrf_rank}))

        if not unique:
            return RerankResult(
                chunks=[],
                reranking_ms=0.0,
                candidates_scored=0,
                model_name=self.model_name,
            )

        t_start = time.perf_counter()
        model = self.load()

        # Score batch-by-batch under lock to prevent parallel CPU contention on 16 GB RAM
        raw_scores: list[float] = []
        with self._lock:
            for start in range(0, len(unique), self.batch_size):
                elapsed = time.perf_counter() - t_start
                if elapsed > self.timeout_seconds:
                    raise RerankerTimeoutError(
                        f"Reranking exceeded timeout of {self.timeout_seconds:.1f}s "
                        f"after scoring {len(raw_scores)}/{len(unique)} candidate(s)."
                    )
                batch = unique[start : start + self.batch_size]
                pairs = [(clean_query, chunk.text) for chunk in batch]
                try:
                    batch_out = model.predict(
                        pairs,
                        batch_size=len(pairs),
                        show_progress_bar=False,
                    )
                except RerankerError:
                    raise
                except Exception as exc:
                    raise RerankerError(
                        f"Reranker inference failed: {type(exc).__name__}: {exc}"
                    ) from exc

                try:
                    score_list = list(batch_out)
                except TypeError as exc:
                    raise RerankerError("Reranker returned a non-iterable score output.") from exc

                if len(score_list) != len(batch):
                    raise RerankerError(
                        f"Reranker score count mismatch: expected {len(batch)}, got {len(score_list)}."
                    )

                for val in score_list:
                    try:
                        fval = float(val)
                    except (TypeError, ValueError) as exc:
                        raise RerankerError("Reranker returned a non-numeric score.") from exc
                    if not math.isfinite(fval):
                        raise RerankerError("Reranker returned a non-finite score (NaN or Inf).")
                    raw_scores.append(fval)

        # Final timeout check after last batch completes
        elapsed_total = time.perf_counter() - t_start
        if elapsed_total > self.timeout_seconds:
            raise RerankerTimeoutError(
                f"Reranking exceeded timeout of {self.timeout_seconds:.1f}s."
            )

        paired = list(zip(unique, raw_scores))
        # Sort by descending raw logit, then ascending original RRF rank, then chunk_id
        paired.sort(key=lambda item: (-item[1], item[0].rrf_rank or 10**9, item[0].chunk_id))

        limit = top_k if top_k is not None else len(paired)
        reranked_chunks: list[RetrievedChunk] = []
        for new_rank, (chunk, score) in enumerate(paired[:limit], start=1):
            reranked_chunks.append(
                chunk.model_copy(
                    update={
                        "final_rank": new_rank,
                        "reranker_rank": new_rank,
                        "reranker_score": round(score, 6),
                    }
                )
            )

        reranking_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return RerankResult(
            chunks=reranked_chunks,
            reranking_ms=reranking_ms,
            candidates_scored=len(unique),
            model_name=self.model_name,
        )
