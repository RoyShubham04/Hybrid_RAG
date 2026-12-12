"""RAG evaluation metrics for Phase 4 (answer quality).

This module replaces the deprecated Phase 0B placeholder metrics (self-
similarity, length heuristics, word-overlap Jaccard) with the real Phase 4
approach:

- Answer generation + LLM-as-judge scoring live in
  ``eval/run_answer_eval.py`` (one judge call per answer; results in
  ``results/answer_quality_raw.jsonl`` / ``answer_quality_summary.csv``).
- The helpers here load and aggregate those result files so other code
  (CLI, notebooks, README generation) can consume the numbers without
  re-implementing the aggregation.

Do NOT score answers in-process here: judging must go through the cached,
throttled, failover-aware harness so quota is spent once and runs resume.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_PATH = RESULTS_DIR / "answer_quality_raw.jsonl"
SUMMARY_PATH = RESULTS_DIR / "answer_quality_summary.csv"

ANSWER_METRIC_KEYS = ("faithfulness", "answer_correctness",
                      "context_precision", "context_recall")


def load_raw_results(path: Path = RAW_PATH) -> List[Dict[str, Any]]:
    """Load per-question judge rows from answer_quality_raw.jsonl."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m eval.run_answer_eval` first."
        )
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_summary(path: Path = SUMMARY_PATH) -> List[Dict[str, str]]:
    """Load the summary CSV rows as dicts (strings, as written)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m eval.run_answer_eval` first."
        )
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(rows: List[Dict[str, Any]],
              by_category: bool = False) -> Dict[str, Dict[str, float]]:
    """Mean metrics per mode (optionally per mode+category).

    Unanswerable rows contribute to `decline_rate`; answerable rows to the
    four LLM-judge metrics. Rows with judge_failed=True are excluded from
    means (they are counted separately in the harness summary).
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row.get("judge_failed"):
            continue
        key = row["mode"]
        if by_category:
            key = f"{row['mode']}|{row['category']}"
        groups.setdefault(key, []).append(row)

    out: Dict[str, Dict[str, float]] = {}
    for key, group in groups.items():
        answerable = [r for r in group if not r["is_unanswerable"]]
        unanswerable = [r for r in group if r["is_unanswerable"]]

        entry: Dict[str, float] = {"n_answerable": len(answerable),
                                   "n_unanswerable": len(unanswerable)}
        for metric in ANSWER_METRIC_KEYS:
            vals = [r[metric] for r in answerable if r.get(metric) is not None]
            entry[f"mean_{metric}"] = (
                sum(vals) / len(vals) if vals else float("nan"))
        declines = [r["decline_score"] for r in unanswerable
                    if r.get("decline_score") is not None]
        entry["decline_rate"] = (
            sum(declines) / len(declines) if declines else float("nan"))
        out[key] = entry
    return out


def compare_modes(rows: List[Dict[str, Any]]) -> str:
    """One-line-per-mode human summary of the aggregate results."""
    agg = aggregate(rows)
    lines = []
    for mode in sorted({k.split("|")[0] for k in agg}):
        e = agg[mode]
        lines.append(
            f"{mode:>8}: faithfulness={e['mean_faithfulness']:.3f} "
            f"correctness={e['mean_answer_correctness']:.3f} "
            f"ctx_precision={e['mean_context_precision']:.3f} "
            f"ctx_recall={e['mean_context_recall']:.3f} "
            f"decline={e['decline_rate']:.3f} "
            f"(n={int(e['n_answerable'])}+{int(e['n_unanswerable'])})"
        )
    return "\n".join(lines)
