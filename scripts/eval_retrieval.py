"""
Purpose: Reproducible retrieval evaluation script comparing Dense-only,
BM25Plus-only, and Hybrid (RRF) on an isolated temporary corpus (`tmp_path`).

Phase 6 Step 6.2 upgrade:
- Supports `--dataset eval_data/retrieval_eval_dataset.json` (28 graded queries,
  13 categories, real chunk IDs from `eval_corpus.json`) while PRESERVING the
  legacy 6-query CLI mode (`--k 3`, `--real-model`).
- Computes all 5 deterministic metrics via `app/services/retrieval_metrics.py`:
  Precision@K, Recall@K, MRR, nDCG@K, Hit Rate@K.
- Excludes absent/no-ground-truth queries honestly (`has_ground_truth=False`).
- Respects per-query `document_filter`.
- Measures real wall-clock latency AND `psutil` process RSS RAM (before load,
  after load, peak observed).
- Prints per-category summary and per-query failure/imperfect-rank analysis.
- Optionally saves structured JSON report via `--save-json <path>`.

Usage:
  # Legacy fast deterministic check (mock encoder, zero model load):
  .\\.venv\\Scripts\\python.exe scripts/eval_retrieval.py --k 3

  # Phase 6 real baseline with cached Qwen/Qwen3-Embedding-0.6B on CPU:
  .\\.venv\\Scripts\\python.exe scripts/eval_retrieval.py \\
      --dataset eval_data/retrieval_eval_dataset.json \\
      --real-model --k 3 --save-json eval_data/baseline_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import get_connection, init_db, utc_now_iso
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.embedding_pipeline import EmbeddingPipeline
from app.services.embedding_service import EmbeddingService
from app.services.reranker_service import RerankerService
from app.services.retrieval_metrics import (
    QueryMetricResult,
    aggregate_metrics,
    evaluate_single_query,
    load_and_validate_dataset,
)
from app.services.rrf_fusion import fuse_with_rrf
from app.services.vector_store import VectorStore


# Preserved legacy 3-doc / 6-query corpus so original CLI behavior never breaks.
CORPUS_DOCS = [
    {
        "document_id": "doc_py",
        "original_filename": "Python_Notes.pdf",
        "total_pages": 3,
        "pages": [
            {"page_number": 1, "extraction_method": "pymupdf", "cleaned_content": "Python 3.11 is a high-level programming language with faster startup and clear syntax."},
            {"page_number": 2, "extraction_method": "pymupdf", "cleaned_content": "Inheritance lets a child class reuse attributes and methods from a parent class (OOP)."},
            {"page_number": 3, "extraction_method": "pymupdf", "cleaned_content": "HTTP 404 means the requested resource was not found on the server."},
        ],
    },
    {
        "document_id": "doc_ml",
        "original_filename": "Machine_Learning.pdf",
        "total_pages": 2,
        "pages": [
            {"page_number": 4, "extraction_method": "pymupdf", "cleaned_content": "Supervised learning trains a predictive model from labelled input-output examples."},
            {"page_number": 5, "extraction_method": "pymupdf", "cleaned_content": "Precision and recall evaluate classification models; F1 is their harmonic mean."},
        ],
    },
    {
        "document_id": "doc_db",
        "original_filename": "SQL_Guide.pdf",
        "total_pages": 2,
        "pages": [
            {"page_number": 6, "extraction_method": "pymupdf", "cleaned_content": "SQL ACID properties guarantee atomicity, consistency, isolation, and durability."},
            {"page_number": 7, "extraction_method": "pymupdf", "cleaned_content": "Document reference number REF-12345 records fee ₹540 with 18% GST."},
        ],
    },
]

EVAL_QUERIES = [
    {"query_id": "LQ01", "category": "semantic", "query": "How does a machine learn from labelled examples?", "document_filter": (), "relevance_map": {"doc_ml_chunk_0001": 3}},
    {"query_id": "LQ02", "category": "exact_id", "query": "What is REF-12345 fee?", "document_filter": (), "relevance_map": {"doc_db_chunk_0002": 3}},
    {"query_id": "LQ03", "category": "status_code", "query": "What is HTTP 404?", "document_filter": (), "relevance_map": {"doc_py_chunk_0003": 3}},
    {"query_id": "LQ04", "category": "version", "query": "Python 3.11 features", "document_filter": (), "relevance_map": {"doc_py_chunk_0001": 3}},
    {"query_id": "LQ05", "category": "technical", "query": "SQL ACID transactions", "document_filter": (), "relevance_map": {"doc_db_chunk_0001": 3}},
    {"query_id": "LQ06", "category": "semantic", "query": "Which feature lets subclasses reuse parent methods?", "document_filter": (), "relevance_map": {"doc_py_chunk_0002": 3}},
]


class _ControlledDemoEncoder:
    """Deterministic axis encoder for fast offline CI runs (NOT a real semantic model)."""

    def encode(self, texts: list[str], **_kwargs) -> list[list[float]]:
        axes = [
            ("supervised", "labelled", "label", "tagged", "machine", "predictive", "overfitting", "generaliz"),
            ("inheritance", "subclass", "derived", "parent", "base class", "oop", "reuse", "method"),
            ("404", "401", "403", "503", "504", "not found", "http", "err-503"),
            ("3.11", "startup", "syntax", "high-level", "python", "sqlite3"),
            ("acid", "atomicity", "durability", "sql", "normalization", "b-tree", "index"),
            ("ref-12345", "540", "gst", "fee", "leave", "department", "stipend", "mem-2023-07"),
            ("precision", "recall", "f1", "harmonic", "classif"),
            ("fruit flies", "genetic", "dna", "biolog"),
        ]
        vecs: list[list[float]] = []
        for text in texts:
            low = text.lower()
            raw = [1.0 if any(k in low for k in grp) else 0.01 for grp in axes]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vecs.append([v / norm for v in raw])
        return vecs


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _fmt(val: float | None) -> str:
    return "—" if val is None else f"{val:.3f}"


def _load_eval_inputs(dataset_path: str | None) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    if not dataset_path:
        return "legacy_demo", CORPUS_DOCS, EVAL_QUERIES

    ds_file = Path(dataset_path)
    dataset = load_and_validate_dataset(ds_file)
    if not dataset.corpus_file:
        raise ValueError(f"Dataset '{ds_file}' does not specify 'corpus_file'.")

    corpus_path = ds_file.parent / dataset.corpus_file
    corpus_raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = list(corpus_raw.get("documents") or [])
    if not docs:
        raise ValueError(f"Corpus file '{corpus_path}' contains no documents.")

    queries = [
        {
            "query_id": q.query_id,
            "category": q.category,
            "query": q.query,
            "document_filter": q.document_filter,
            "relevance_map": q.relevance_map,
        }
        for q in dataset.queries
    ]
    return dataset.name, docs, queries


def _make_real_loader(dtype_mode: str):
    """Build a SentenceTransformer CPU loader with explicit dtype for benchmarking."""
    if dtype_mode == "auto":
        return None

    def _load():
        import torch
        from sentence_transformers import SentenceTransformer

        dtype_obj = torch.float32 if dtype_mode == "float32" else torch.bfloat16
        model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-0.6B",
            device="cpu",
            model_kwargs={"dtype": dtype_obj},
        )
        if getattr(model, "tokenizer", None) is not None:
            model.tokenizer.padding_side = "left"
        model.max_seq_length = 1024
        return model

    return _load


class _MockRerankerModel:
    def predict(self, pairs, **_kwargs):
        scores = []
        for q, doc in pairs:
            q_toks = set(q.lower().split())
            d_toks = set(doc.lower().split())
            scores.append(float(len(q_toks & d_toks)))
        return scores


def run_eval(
    *,
    dataset_path: str | None = None,
    use_real_model: bool = False,
    with_reranker: bool = False,
    reranker_k: int = 10,
    dtype_mode: str = "auto",
    top_k: int = 3,
    candidate_k: int = 20,
    rrf_k: int = 60,
    save_json: str | None = None,
) -> dict[str, Any]:
    dataset_name, corpus_docs, eval_queries = _load_eval_inputs(dataset_path)
    rss_before_mb = _rss_mb()
    rss_peak_mb = rss_before_mb

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "eval.db"
        chroma_dir = tmp_path / "chroma"
        init_db(db_path)

        now = utc_now_iso()
        with get_connection(db_path) as conn:
            for d in corpus_docs:
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, original_filename, stored_filename, file_hash,
                        file_size_bytes, total_pages, processing_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 100, ?, 'extracted', ?, ?)
                    """,
                    (
                        d["document_id"],
                        d["original_filename"],
                        f"{d['document_id']}.pdf",
                        d["document_id"],
                        d["total_pages"],
                        now,
                        now,
                    ),
                )

        dim = 1024 if use_real_model else 8
        loader = _make_real_loader(dtype_mode) if use_real_model else _ControlledDemoEncoder
        store = VectorStore(chroma_dir, embedding_dim=dim, normalized=True)
        emb = EmbeddingService(expected_dim=dim, normalize=True, model_loader=loader)
        pipeline = EmbeddingPipeline(db_path=db_path, vector_store=store, embedding_service=emb)

        t0 = time.perf_counter()
        for doc in corpus_docs:
            pipeline.process_document(doc)
        index_ms = round((time.perf_counter() - t0) * 1000, 1)

        rss_after_index_mb = _rss_mb()
        rss_peak_mb = max(rss_peak_mb, rss_after_index_mb)

        bm25 = BM25Retriever()
        bm25.rebuild_from_vector_store(store)
        dense = DenseRetriever(embedding_service=emb, vector_store=store)

        mode_label = (
            f"REAL Qwen/Qwen3-Embedding-0.6B (CPU, dtype={dtype_mode})"
            if use_real_model
            else "Controlled Deterministic Mock Encoder"
        )
        print(f"=== PageSage AI Retrieval Baseline [{mode_label}] ===")
        print(
            f"Dataset: {dataset_name} | Corpus: {len(corpus_docs)} docs, {store.count_total()} chunks | "
            f"Indexing: {index_ms} ms | K={top_k}, candidate_k={candidate_k}, rrf_k={rrf_k}"
        )
        print(
            f"RAM (RSS): before={rss_before_mb} MB | after_index={rss_after_index_mb} MB | "
            f"model_load_ms={emb.last_load_duration_ms}\n"
        )

        methods = ("dense", "bm25", "hybrid", "hybrid_reranked") if with_reranker else ("dense", "bm25", "hybrid")
        per_method: dict[str, list[QueryMetricResult]] = {m: [] for m in methods}
        latencies_ms: dict[str, list[float]] = {m: [] for m in methods}

        reranker_svc: RerankerService | None = None
        if with_reranker:
            rr_loader = None if use_real_model else _MockRerankerModel
            reranker_svc = RerankerService(
                device="cpu",
                batch_size=2,
                max_length=1024,
                timeout_seconds=180.0,
                model_loader=rr_loader,
            )

        for item in eval_queries:
            qid = item["query_id"]
            cat = item["category"]
            q_text = item["query"]
            doc_filter = list(item["document_filter"]) or None
            rel_map = item["relevance_map"]

            t_d0 = time.perf_counter()
            d_res = dense.search(q_text, top_k=candidate_k, document_ids=doc_filter).candidates
            d_ms = (time.perf_counter() - t_d0) * 1000

            t_b0 = time.perf_counter()
            b_res = bm25.search(q_text, top_k=candidate_k, document_ids=doc_filter)
            b_ms = (time.perf_counter() - t_b0) * 1000

            t_h0 = time.perf_counter()
            fusion_limit = max(top_k, reranker_k) if with_reranker else top_k
            h_pool = fuse_with_rrf(dense_results=d_res, bm25_results=b_res, top_k=fusion_limit, rrf_k=rrf_k)
            h_ms = d_ms + b_ms + ((time.perf_counter() - t_h0) * 1000)
            h_res = h_pool[:top_k]

            latencies_ms["dense"].append(d_ms)
            latencies_ms["bm25"].append(b_ms)
            latencies_ms["hybrid"].append(h_ms)

            eval_map = {"dense": d_res, "bm25": b_res, "hybrid": h_res}
            if with_reranker and reranker_svc is not None:
                if h_pool:
                    rr_out = reranker_svc.rerank(q_text, h_pool[:reranker_k], top_k=top_k)
                    eval_map["hybrid_reranked"] = rr_out.chunks
                    latencies_ms["hybrid_reranked"].append(h_ms + rr_out.reranking_ms)
                else:
                    eval_map["hybrid_reranked"] = []
                    latencies_ms["hybrid_reranked"].append(h_ms)

            for name in methods:
                res = evaluate_single_query(
                    query_id=qid,
                    category=cat,
                    retrieved_ids=[c.chunk_id for c in eval_map[name]],
                    relevance_map=rel_map,
                    k=top_k,
                )
                per_method[name].append(res)

            rss_peak_mb = max(rss_peak_mb, _rss_mb())

        if reranker_svc is not None:
            reranker_svc.unload()

        # Summary table across all 5 metrics
        summaries = {name: aggregate_metrics(results, k=top_k) for name, results in per_method.items()}
        print("--- Overall Summary Metrics ---")
        print(
            f"{'Method':15s} | {'P@' + str(top_k):6s} | {'R@' + str(top_k):6s} | {'MRR':6s} | "
            f"{'nDCG@' + str(top_k):6s} | {'Hit@' + str(top_k):6s} | {'Avg ms':8s} | {'P95 ms':8s}"
        )
        print("-" * 86)
        for name in methods:
            agg = summaries[name]
            avg_ms = sum(latencies_ms[name]) / max(1, len(latencies_ms[name]))
            p95_ms = _percentile(latencies_ms[name], 95)
            print(
                f"{name:15s} | {_fmt(agg.mean_precision_at_k):6s} | {_fmt(agg.mean_recall_at_k):6s} | "
                f"{_fmt(agg.mrr):6s} | {_fmt(agg.mean_ndcg_at_k):6s} | {_fmt(agg.hit_rate_at_k):6s} | "
                f"{avg_ms:8.1f} | {p95_ms:8.1f}"
            )

        sample_agg = summaries["hybrid"]
        print(
            f"\nEvaluated queries: {sample_agg.evaluated_count}/{sample_agg.total_queries} "
            f"(skipped absent/no-ground-truth: {sample_agg.skipped_no_ground_truth})"
        )
        print(f"Peak observed RSS RAM: {rss_peak_mb} MB")

        # Per-category nDCG@K comparison
        cats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for name in methods:
            for r in per_method[name]:
                if r.has_ground_truth and r.ndcg_at_k is not None:
                    cats[r.category][name].append(r.ndcg_at_k)

        if cats:
            print(f"\n--- Per-Category nDCG@{top_k} ---")
            print(f"{'Category':23s} | {'n':>2s} | {'Dense':6s} | {'BM25':6s} | {'Hybrid':6s}" + (" | Rerank" if with_reranker else ""))
            print("-" * (64 if with_reranker else 55))
            for cat in sorted(cats):
                n_cat = len(cats[cat]["hybrid"])
                d_avg = sum(cats[cat]["dense"]) / n_cat
                b_avg = sum(cats[cat]["bm25"]) / n_cat
                h_avg = sum(cats[cat]["hybrid"]) / n_cat
                line = f"{cat:23s} | {n_cat:2d} | {d_avg:6.3f} | {b_avg:6.3f} | {h_avg:6.3f}"
                if with_reranker:
                    rr_avg = sum(cats[cat]["hybrid_reranked"]) / n_cat
                    line += f" | {rr_avg:6.3f}"
                print(line)

        # Per-query failures or imperfect rankings (any method nDCG < 1.0)
        imperfect_rows = []
        for idx, item in enumerate(eval_queries):
            d_r = per_method["dense"][idx]
            b_r = per_method["bm25"][idx]
            h_r = per_method["hybrid"][idx]
            if not h_r.has_ground_truth:
                continue
            if (d_r.ndcg_at_k or 0.0) < 0.999 or (b_r.ndcg_at_k or 0.0) < 0.999 or (h_r.ndcg_at_k or 0.0) < 0.999:
                imperfect_rows.append((item, d_r, b_r, h_r))

        print(f"\n--- Queries With Imperfect Ranking (nDCG@{top_k} < 1.000): {len(imperfect_rows)} ---")
        for item, d_r, b_r, h_r in imperfect_rows:
            print(
                f"  {item['query_id']} [{item['category']}] "
                f"D={_fmt(d_r.ndcg_at_k)}(r1={d_r.first_relevant_rank}) | "
                f"B={_fmt(b_r.ndcg_at_k)}(r1={b_r.first_relevant_rank}) | "
                f"H={_fmt(h_r.ndcg_at_k)}(r1={h_r.first_relevant_rank}) :: {item['query']}"
            )

        emb.unload()
        store.close()

        report = {
            "dataset": dataset_name,
            "encoder_mode": f"real_qwen3_embedding_0.6b_{dtype_mode}" if use_real_model else "controlled_mock",
            "corpus_docs": len(corpus_docs),
            "corpus_chunks": sum(len(d["pages"]) for d in corpus_docs),
            "k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "indexing_ms": index_ms,
            "model_load_ms": emb.last_load_duration_ms,
            "ram_rss_mb": {
                "before": rss_before_mb,
                "after_index": rss_after_index_mb,
                "peak": rss_peak_mb,
            },
            "summary": {
                name: {
                    "evaluated_count": summaries[name].evaluated_count,
                    "skipped_no_ground_truth": summaries[name].skipped_no_ground_truth,
                    "precision_at_k": round(summaries[name].mean_precision_at_k, 4) if summaries[name].mean_precision_at_k is not None else None,
                    "recall_at_k": round(summaries[name].mean_recall_at_k, 4) if summaries[name].mean_recall_at_k is not None else None,
                    "mrr": round(summaries[name].mrr, 4) if summaries[name].mrr is not None else None,
                    "ndcg_at_k": round(summaries[name].mean_ndcg_at_k, 4) if summaries[name].mean_ndcg_at_k is not None else None,
                    "hit_rate_at_k": round(summaries[name].hit_rate_at_k, 4) if summaries[name].hit_rate_at_k is not None else None,
                    "avg_latency_ms": round(sum(latencies_ms[name]) / max(1, len(latencies_ms[name])), 2),
                    "p95_latency_ms": round(_percentile(latencies_ms[name], 95), 2),
                }
                for name in methods
            },
            "per_query": [
                {
                    "query_id": eval_queries[i]["query_id"],
                    "category": eval_queries[i]["category"],
                    "query": eval_queries[i]["query"],
                    "has_ground_truth": per_method["hybrid"][i].has_ground_truth,
                    "dense_ndcg": round(per_method["dense"][i].ndcg_at_k, 4) if per_method["dense"][i].ndcg_at_k is not None else None,
                    "bm25_ndcg": round(per_method["bm25"][i].ndcg_at_k, 4) if per_method["bm25"][i].ndcg_at_k is not None else None,
                    "hybrid_ndcg": round(per_method["hybrid"][i].ndcg_at_k, 4) if per_method["hybrid"][i].ndcg_at_k is not None else None,
                    "hybrid_top_k": list(per_method["hybrid"][i].retrieved_ids_top_k),
                }
                for i in range(len(eval_queries))
            ],
        }

        if save_json:
            out_path = Path(save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved baseline JSON report -> {out_path}")

        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Dense, BM25Plus, and Hybrid (RRF) retrieval.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to validated JSON eval dataset (e.g. eval_data/retrieval_eval_dataset.json).")
    parser.add_argument("--real-model", action="store_true", help="Use cached Qwen/Qwen3-Embedding-0.6B on CPU.")
    parser.add_argument("--with-reranker", action="store_true", help="Also evaluate Hybrid RRF + Reranker (uses cached Qwen3-Reranker-0.6B when --real-model).")
    parser.add_argument("--reranker-k", type=int, default=10, help="Candidate count passed into reranker (default 10).")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto", help="Override CPU torch dtype for benchmarking.")
    parser.add_argument("--k", type=int, default=3, help="Cutoff K for Precision@K, Recall@K, MRR, nDCG@K, Hit Rate@K.")
    parser.add_argument("--candidate-k", type=int, default=20, help="Candidates requested from Dense and BM25Plus.")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional output path for structured JSON report.")
    args = parser.parse_args()
    run_eval(
        dataset_path=args.dataset,
        use_real_model=args.real_model,
        with_reranker=args.with_reranker,
        reranker_k=max(1, args.reranker_k),
        dtype_mode=args.dtype,
        top_k=max(1, args.k),
        candidate_k=max(1, args.candidate_k),
        rrf_k=max(1, args.rrf_k),
        save_json=args.save_json,
    )
