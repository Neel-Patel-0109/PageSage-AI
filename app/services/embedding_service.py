"""
Purpose: CPU-first embedding model wrapper for `Qwen/Qwen3-Embedding-0.6B` (Phase 3).

Why this module exists:
1. Lazy-loads the model ONCE when actually needed (never at FastAPI startup,
   never reloaded per chunk or per PDF).
2. Prevents concurrent model loads with a thread lock (important on 16 GB RAM).
3. Enforces consistent configuration between document chunks and future Phase 4
   search queries:
   - Model: `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0, 1024 dimensions)
   - Tokenizer: `padding_side="left"` (required for Qwen3 last-token pooling)
   - Device: `cpu`
   - Normalization: L2 unit vectors (`normalize_embeddings=True`) for cosine search
   - Documents: encoded WITHOUT `prompt_name`
   - Future queries: encoded WITH `prompt_name="query"`
4. Validates every output vector (count, dimension, finite values — no NaN/Inf).
5. Exposes `unload()` so heavy model weights can be freed between phases on RAM-tight laptops.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from typing import Any, Callable, Sequence

logger = logging.getLogger("pagesage.embeddings")


class EmbeddingError(RuntimeError):
    """Raised when embedding model loading, encoding, or vector validation fails."""


class EmbeddingService:
    """Thread-safe, lazy-loaded wrapper around SentenceTransformers on CPU."""

    def __init__(
        self,
        *,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        model_version: str = "qwen3-emb-0.6b-v1",
        device: str = "cpu",
        expected_dim: int = 1024,
        max_length: int = 1024,
        batch_size: int = 4,
        normalize: bool = True,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.model_name = model_name.strip()
        self.model_version = model_version.strip()
        self.device = (device or "cpu").strip().lower()
        self.expected_dim = int(expected_dim)
        self.max_length = max(64, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self.normalize = bool(normalize)

        # Optional loader injection makes deterministic unit tests possible without
        # downloading ~1.2 GB weights during CI.
        self._model_loader = model_loader
        self._model: Any = None
        self._lock = threading.Lock()
        self.last_load_duration_ms: int | None = None

    @property
    def is_loaded(self) -> bool:
        """True if the embedding model is currently resident in RAM."""
        return self._model is not None

    def get_config_summary(self) -> dict[str, Any]:
        """Return safe configuration metadata (no filesystem paths or secrets)."""
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "device": self.device,
            "expected_dim": self.expected_dim,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "normalize": self.normalize,
            "is_loaded": self.is_loaded,
            "last_load_duration_ms": self.last_load_duration_ms,
        }

    def _default_loader(self) -> Any:
        """Load `Qwen/Qwen3-Embedding-0.6B` with SentenceTransformers on CPU."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:
            raise EmbeddingError(
                f"sentence-transformers is not available ({type(exc).__name__})."
            ) from exc

        logger.info(
            "Loading embedding model '%s' on device='%s' (max_length=%d)...",
            self.model_name,
            self.device,
            self.max_length,
        )
        # Phase 6 Step 6.2 finding: default `torch.bfloat16` stalled >180s on this CPU;
        # `torch.float32` completed the full 28-query benchmark cleanly.
        model_kwargs: dict[str, Any] = {}
        if self.device == "cpu":
            import torch

            model_kwargs["dtype"] = torch.float32

        # Left padding is strongly recommended for causal Qwen3-Embedding last-token pooling.
        model = SentenceTransformer(
            self.model_name,
            device=self.device,
            tokenizer_kwargs={"padding_side": "left"},
            model_kwargs=model_kwargs,
        )
        # Cap sequence length to protect laptop CPU RAM and latency.
        if hasattr(model, "max_seq_length"):
            model.max_seq_length = self.max_length
        return model

    def load(self) -> Any:
        """Lazy-load the model once under a lock; returns the model instance."""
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
                    "Embedding model '%s' loaded in %d ms.",
                    self.model_name,
                    self.last_load_duration_ms,
                )
                return self._model
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}': "
                    f"{type(exc).__name__}: {exc}. "
                    "Check internet connection for the first download or verify local Hugging Face cache."
                ) from exc

    def unload(self) -> None:
        """Release model references from RAM and trigger garbage collection."""
        with self._lock:
            if self._model is None:
                return
            self._model = None
            gc.collect()
            logger.info("Embedding model '%s' unloaded from memory.", self.model_name)

    def count_tokens(self, text: str) -> int:
        """
        Count tokens using the loaded model's real tokenizer when available.

        Falls back to `chunker.estimate_tokens` if the tokenizer is unavailable
        so chunking does not forcibly trigger a ~1.2 GB model download.
        """
        if not text or not text.strip():
            return 0
        if self._model is not None and hasattr(self._model, "tokenizer"):
            tokenizer = self._model.tokenizer
            try:
                encoded = tokenizer.encode(text, add_special_tokens=False)
                return len(encoded)
            except Exception:
                pass
        from app.services.chunker import estimate_tokens

        return estimate_tokens(text)

    def _validate_vectors(self, raw_vectors: Any, expected_count: int) -> list[list[float]]:
        """Convert model output to plain Python float lists and validate shape & finiteness."""
        if hasattr(raw_vectors, "tolist"):
            matrix = raw_vectors.tolist()
        else:
            matrix = list(raw_vectors)

        if len(matrix) != expected_count:
            raise EmbeddingError(
                f"Embedding count mismatch: expected {expected_count}, got {len(matrix)}."
            )

        validated: list[list[float]] = []
        for idx, row in enumerate(matrix):
            if len(row) != self.expected_dim:
                raise EmbeddingError(
                    f"Embedding dimension mismatch at index {idx}: "
                    f"expected {self.expected_dim}, got {len(row)}."
                )
            floats: list[float] = []
            for value in row:
                fval = float(value)
                if not math.isfinite(fval):
                    raise EmbeddingError(
                        f"Non-finite embedding value ({fval!r}) returned at vector index {idx}."
                    )
                floats.append(fval)
            validated.append(floats)
        return validated

    def _encode_batch(self, texts: list[str], *, prompt_name: str | None) -> list[list[float]]:
        """Encode one batch of non-empty texts with consistent settings."""
        model = self.load()
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "normalize_embeddings": self.normalize,
            "show_progress_bar": False,
        }
        if prompt_name:
            # Qwen3-Embedding defines `prompts["query"]`; MiniLM/BGE-small may leave `prompts` empty.
            model_prompts = getattr(model, "prompts", None)
            if not isinstance(model_prompts, dict) or prompt_name in model_prompts:
                kwargs["prompt_name"] = prompt_name

        # Keep encode serialized under the lock on CPU so concurrent calls never
        # spike memory usage on a 16 GB laptop.
        with self._lock:
            try:
                raw_vectors = model.encode(texts, **kwargs)
            except Exception as exc:
                raise EmbeddingError(
                    f"Embedding generation failed for batch of {len(texts)} text(s): "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        return self._validate_vectors(raw_vectors, expected_count=len(texts))

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        on_batch_done: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """
        Generate embeddings for document chunks in RAM-safe batches.

        Documents are encoded WITHOUT `prompt_name`, matching the official
        `Qwen/Qwen3-Embedding-0.6B` usage instructions.
        """
        if not texts:
            return []

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Cannot embed empty text at index {idx}.")
            cleaned_texts.append(text.strip())

        all_vectors: list[list[float]] = []
        total = len(cleaned_texts)
        for start in range(0, total, self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            vectors = self._encode_batch(batch, prompt_name=None)
            all_vectors.extend(vectors)
            if on_batch_done is not None:
                on_batch_done(min(start + len(batch), total), total)

        return all_vectors

    def encode_query(self, query: str) -> list[float]:
        """
        Generate a single query embedding using `prompt_name="query"`.

        Reserved for Phase 4 semantic retrieval; guarantees the query uses the
        exact same model, dimension, and normalization as stored document chunks.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query text must not be empty.")
        vectors = self._encode_batch([query.strip()], prompt_name="query")
        return vectors[0]
