"""
Purpose: Standalone CPU feasibility benchmark for `Qwen/Qwen3-Reranker-0.6B`
(Phase 6, Step 6.3).

Measures honestly on this laptop:
1. Compatibility with installed `sentence-transformers==6.3.0` / `transformers==5.27.1`.
2. Load time (first run includes downloading ~1.2 GB weights from Hugging Face).
3. Real process RAM (RSS) before load, after load, peak during inference, and after unload.
4. Real CPU reranking latency (total ms and ms per candidate) with small batches.
5. Sanity ranking check on real passages from `eval_data/eval_corpus.json`
   (including biological vs OOP inheritance distractor and exact code `REF-12345`).

NOTE: Outputs raw logit differences (`yes` - `no`) — NOT calibrated probabilities.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _load_sample_passages(limit: int) -> list[tuple[str, str]]:
    corpus_path = PROJECT_ROOT / "eval_data" / "eval_corpus.json"
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    all_items: dict[str, str] = {}
    for doc in raw["documents"]:
        for idx, page in enumerate(doc["pages"], start=1):
            cid = f"{doc['document_id']}_chunk_{idx:04d}"
            all_items[cid] = page["cleaned_content"]

    # Always include target passages + distractors when sampling < 16 chunks
    priority = [
        "doc_py_eval_chunk_0002",  # OOP inheritance (target for RQ014)
        "doc_ml_eval_chunk_0004",  # Biological inheritance (distractor for RQ014)
        "doc_hr_eval_chunk_0002",  # REF-12345 fee (target for RQ010)
    ]
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for cid in priority + list(all_items.keys()):
        if cid in all_items and cid not in seen:
            seen.add(cid)
            selected.append((cid, all_items[cid]))
        if len(selected) >= limit:
            break
    return selected


def run_benchmark(
    *,
    model_name: str = "Qwen/Qwen3-Reranker-0.6B",
    dtype_mode: str = "float32",
    candidate_count: int = 8,
    batch_size: int = 2,
    max_length: int = 1024,
) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    vm = psutil.virtual_memory()
    print(f"=== Qwen3-Reranker CPU Feasibility Benchmark ===")
    print(f"Model: {model_name} | dtype={dtype_mode} | candidates={candidate_count} | batch_size={batch_size} | max_length={max_length}")
    print(f"System RAM: total={vm.total / 1024**3:.2f} GB | avail={vm.available / 1024**3:.2f} GB ({vm.percent}% used)")

    rss_before = _rss_mb()
    print(f"RSS before load: {rss_before} MB")

    dtype_obj = torch.float32 if dtype_mode == "float32" else torch.bfloat16
    t_load0 = time.perf_counter()
    model = CrossEncoder(
        model_name,
        device="cpu",
        max_length=max_length,
        model_kwargs={"dtype": dtype_obj},
    )
    load_s = round(time.perf_counter() - t_load0, 2)
    rss_after_load = _rss_mb()
    print(f"Load time (incl. download if uncached): {load_s} s")
    print(f"RSS after load: {rss_after_load} MB (+{round(rss_after_load - rss_before, 1)} MB)")

    passages = _load_sample_passages(candidate_count)
    # Intentionally include OOP vs Biology distractor & REF-12345 exact-ID passage
    test_queries = [
        ("RQ014_paraphrased", "Which software design mechanism lets a derived class reuse logic from its base class?"),
        ("RQ010_exact_id", "What fee is listed under reference REF-12345?"),
    ]

    rss_peak = rss_after_load
    for label, query in test_queries:
        pairs = [(query, text) for _cid, text in passages]
        t0 = time.perf_counter()
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        per_cand_ms = round(elapsed_ms / max(1, len(pairs)), 1)
        rss_now = _rss_mb()
        rss_peak = max(rss_peak, rss_now)

        ranked = sorted(
            [(float(s), cid) for s, (cid, _t) in zip(scores, passages)],
            key=lambda x: (-x[0], x[1]),
        )
        print(f"\n[{label}] {query}")
        print(f"  Latency: {elapsed_ms} ms total ({per_cand_ms} ms/candidate) | RSS={rss_now} MB")
        print("  Top 4 (raw logit diff, uncalibrated sigmoid display):")
        for rank, (logit, cid) in enumerate(ranked[:4], start=1):
            print(f"    #{rank}: {cid:24s} | logit={logit:+.4f} | sigmoid={_sigmoid(logit):.4f}")

    # Release memory cleanly
    del model
    gc.collect()
    rss_after_unload = _rss_mb()
    print(f"\nPeak observed RSS: {rss_peak} MB | RSS after unload+gc: {rss_after_unload} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Qwen/Qwen3-Reranker-0.6B on CPU.")
    parser.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    run_benchmark(
        model_name=args.model,
        dtype_mode=args.dtype,
        candidate_count=max(1, args.candidates),
        batch_size=max(1, args.batch_size),
        max_length=max(128, args.max_length),
    )
