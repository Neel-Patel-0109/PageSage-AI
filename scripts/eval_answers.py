"""
Purpose: Answer-quality evaluation harness for Phase 5 (16 representative questions).

Clearly separates:
  - AUTOMATED checks: citation label validity, expected abstention behavior,
    rejected invalid citation count, and real latency measurement.
  - HUMAN judgment: answer correctness, faithfulness to evidence, unsupported
    claims/hallucinations, and nuance on partial/conflicting evidence.

Usage:
  # List the 16 evaluation questions & rubric (no model required):
  .\\.venv\\Scripts\\python.exe scripts/eval_answers.py --list-only

  # Run live against your running FastAPI + Ollama server (requires completed PDFs):
  .\\.venv\\Scripts\\python.exe scripts/eval_answers.py --api-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx

EVAL_QUESTIONS: list[dict[str, Any]] = [
    {"id": "Q01", "category": "definition", "expect_abstain": False, "query": "What is normalization in DBMS?"},
    {"id": "Q02", "category": "factual", "expect_abstain": False, "query": "What does HTTP 403 mean?"},
    {"id": "Q03", "category": "technical", "expect_abstain": False, "query": "What is the difference between HTTP 401 and HTTP 403?"},
    {"id": "Q04", "category": "numeric", "expect_abstain": False, "query": "How many annual leaves do IT employees receive?"},
    {"id": "Q05", "category": "date_amount_id", "expect_abstain": False, "query": "What fee amount and date are listed for reference REF-12345?"},
    {"id": "Q06", "category": "paraphrased", "expect_abstain": False, "query": "How does a machine learn to make predictions from labelled examples?"},
    {"id": "Q07", "category": "paraphrased", "expect_abstain": False, "query": "Which programming feature lets a child class reuse parent methods?"},
    {"id": "Q08", "category": "table", "expect_abstain": False, "query": "Compare employee counts and annual leave days across departments."},
    {"id": "Q09", "category": "multi_chunk", "expect_abstain": False, "query": "Summarize supervised learning and how classification models are evaluated."},
    {"id": "Q10", "category": "multi_pdf", "expect_abstain": False, "query": "How do Python and SQL concepts complement each other in the uploaded notes?"},
    {"id": "Q11", "category": "version", "expect_abstain": False, "query": "What improvement does Python 3.11 introduce?"},
    {"id": "Q12", "category": "technical", "expect_abstain": False, "query": "Explain SQL ACID properties."},
    {"id": "Q13", "category": "partial", "expect_abstain": False, "query": "What is normalization and what are all its disadvantages?"},
    {"id": "Q14", "category": "unanswerable", "expect_abstain": True, "query": "What was the company's total revenue in 2099?"},
    {"id": "Q15", "category": "unanswerable", "expect_abstain": True, "query": "Who won the 1930 FIFA World Cup?"},
    {"id": "Q16", "category": "conflicting", "expect_abstain": False, "query": "Do the uploaded policies agree on the number of annual leave days?"},
]

HUMAN_RUBRIC = [
    "1. Correctness (0-2): Factually matches the cited PDF passage(s)?",
    "2. Faithfulness (0-2): Uses ONLY retrieved evidence with zero outside guesses?",
    "3. Citation accuracy (0-2): Every cited [S#] actually supports the claim?",
    "4. Citation coverage (0-2): All key factual claims have a valid [S#]?",
    "5. Honesty on gaps/conflicts (0-2): Clearly flags missing/partial/conflicting info?",
]


def list_questions() -> None:
    print(f"=== PageSage AI Phase 5 Answer Evaluation Set ({len(EVAL_QUESTIONS)} questions) ===\n")
    for q in EVAL_QUESTIONS:
        tag = "ABSTAIN" if q["expect_abstain"] else "ANSWER "
        print(f"{q['id']} | {tag} | {q['category']:14s} | {q['query']}")
    print("\n--- Human Judgment Rubric (manual review — not automated!) ---")
    for line in HUMAN_RUBRIC:
        print(" ", line)


def run_live(api_url: str, timeout_s: float) -> int:
    base = api_url.rstrip("/")
    print(f"Running {len(EVAL_QUESTIONS)} questions against {base}/api/chat/ask ...\n")
    results: list[dict[str, Any]] = []
    auto_abstain_ok = 0
    auto_cite_ok = 0
    total_invalid_cites = 0

    with httpx.Client(timeout=timeout_s) as client:
        for q in EVAL_QUESTIONS:
            t0 = time.perf_counter()
            resp = client.post(f"{base}/api/chat/ask", json={"query": q["query"], "top_k": 8})
            wall_ms = round((time.perf_counter() - t0) * 1000, 1)
            if resp.status_code != 200:
                print(f"[{q['id']}] HTTP {resp.status_code}: {resp.text[:160]}")
                results.append({"id": q["id"], "error": f"HTTP {resp.status_code}"})
                continue

            data = resp.json()
            abstained = bool(data.get("insufficient_evidence"))
            cites = data.get("citations") or []
            invalid = data.get("invalid_citation_labels") or []
            total_invalid_cites += len(invalid)

            abstain_match = (abstained == q["expect_abstain"])
            if abstain_match:
                auto_abstain_ok += 1
            cite_ok = (len(cites) > 0) if not q["expect_abstain"] else (len(cites) == 0)
            if cite_ok:
                auto_cite_ok += 1

            print(
                f"[{q['id']}] {q['category']:14s} | abstain={abstained} (ok={abstain_match}) | "
                f"cites={len(cites)} invalid={len(invalid)} | {wall_ms} ms"
            )
            results.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "query": q["query"],
                    "wall_ms": wall_ms,
                    "insufficient_evidence": abstained,
                    "citations": cites,
                    "invalid_citation_labels": invalid,
                    "answer": data.get("answer", ""),
                }
            )

    n = len(EVAL_QUESTIONS)
    print("\n--- Automated Summary (Verify Faithfulness Manually!) ---")
    print(f"Abstention expectation match: {auto_abstain_ok}/{n}")
    print(f"Citation presence check:      {auto_cite_ok}/{n}")
    print(f"Total invalid labels caught:  {total_invalid_cites}")
    print("\n--- Human Review Rubric ---")
    for line in HUMAN_RUBRIC:
        print(" ", line)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PageSage AI Phase 5 Answer Evaluation Harness.")
    parser.add_argument("--list-only", action="store_true", help="Print the 16 evaluation questions and rubric.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Running FastAPI base URL.")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-question timeout in seconds.")
    args = parser.parse_args()

    if args.list_only:
        list_questions()
        sys.exit(0)
    sys.exit(run_live(args.api_url, args.timeout))
