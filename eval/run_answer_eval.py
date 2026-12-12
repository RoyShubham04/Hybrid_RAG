#!/usr/bin/env python3
"""Phase 4: Answer-quality evaluation (LLM-as-judge).

Generates answers for every dataset question with each retrieval mode
(Vector / BM25 / Hybrid) through the SAME shared code path the app uses
(rag.retrieval.retrieve + rag.generation.generate_answer), then scores
each answer with a single-call LLM-as-judge rubric on Gemini.

Why LLM-as-judge instead of RAGAS?
    RAGAS (installed in pyproject.toml) makes roughly 10-30 judge LLM
    calls per question (claim decomposition, verification statements,
    per-metric judging). For 48 questions x 3 modes = 144 rows, that is
    thousands of calls on a free tier. The rubric judge needs exactly one
    judge call per row (144 total), reuses the project's key-failover +
    SQLite-cache + throttle infrastructure, and its metric definitions
    mirror RAGAS: faithfulness, answer correctness, context precision
    and context recall.

The 12 `unanswerable` questions (no evidence exists in the corpus) are
scored on whether the system declines instead of hallucinating.

Caching/resume (evaluation_cache.db):
    answer_cache  -> generated answer per (question, mode)
    judge_cache   -> judge scores per (question, mode)
    Both keys embed CACHE_VERSION. Rows whose judging failed to parse are
    NOT cached, so the next run retries only the judging.

Usage:
    python -m eval.run_answer_eval [--subset N] [--recompute] [--rpm N]
                                   [--ids q001,q002]
"""
from __future__ import annotations
import argparse
import sqlite3
import json
import hashlib
import csv
import time
from pathlib import Path
from typing import Optional
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_PATH = PROJECT_ROOT / "evaluation_cache.db"
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.jsonl"

# Bump when generation/judging logic changes so stale cached rows are
# never silently reused (cache keys do not detect code changes otherwise).
CACHE_VERSION = "v4_llm_judge_4metrics_doc_authors"

# Answer-generation context size (same as the app default, config.TOP_K).
GEN_TOP_K = 5

# Default judge/answer throttle (calls per minute, per active API key).
DEFAULT_RPM = 25

# Judge attempts before a row is marked judge_failed (attempt 2 appends a
# stricter "JSON only" reminder; a failed row is left uncached so the next
# run retries it).
JUDGE_ATTEMPTS = 2

ANSWER_METRIC_KEYS = ("faithfulness", "answer_correctness",
                      "context_precision", "context_recall")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def load_dataset():
    """Load dataset.jsonl, yielding records one at a time."""
    with open(DATASET_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def get_query_hash(kind: str, question: str, mode: str) -> str:
    """Cache key for a (version, kind, question, mode) tuple."""
    raw = f"{CACHE_VERSION}|{kind}|{question}|{mode}"
    return hashlib.md5(raw.encode()).hexdigest()


class RateLimiter:
    """Simple per-minute throttle applied around every LLM call."""

    def __init__(self, rpm: float):
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last = 0.0

    def wait(self):
        if self.min_interval <= 0:
            return
        delta = time.monotonic() - self._last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self._last = time.monotonic()


# ---------------------------------------------------------------------------
# Cache (two tables: answers and judge scores)
# ---------------------------------------------------------------------------

def init_cache_db(cache_conn: sqlite3.Connection):
    cache_conn.execute(
        """CREATE TABLE IF NOT EXISTS answer_cache (
            query_hash TEXT PRIMARY KEY,
            result_json TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    cache_conn.execute(
        """CREATE TABLE IF NOT EXISTS judge_cache (
            query_hash TEXT PRIMARY KEY,
            result_json TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    cache_conn.commit()


def load_cached(cache_conn: sqlite3.Connection, table: str, query_hash: str):
    cur = cache_conn.cursor()
    cur.execute(f"SELECT result_json FROM {table} WHERE query_hash=?", (query_hash,))
    row = cur.fetchone()
    return json.loads(row[0]) if row else None


def record_cached(cache_conn: sqlite3.Connection, table: str, query_hash: str, result: dict):
    cur = cache_conn.cursor()
    cur.execute(
        f"INSERT OR REPLACE INTO {table} (query_hash, result_json) VALUES (?, ?)",
        (query_hash, json.dumps(result, ensure_ascii=False)),
    )
    cache_conn.commit()


# ---------------------------------------------------------------------------
# Corpus + retrieval (same shared path as Phase 3)
# ---------------------------------------------------------------------------

def load_corpus_docs():
    """Index every corpus PDF into one shared retrieval space."""
    from rag.ingest import index_pdf
    corpus_dir = PROJECT_ROOT / "docs" / "corpus"

    pdf_paths = sorted(corpus_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {corpus_dir}")

    resources = []
    for pdf_path in pdf_paths:
        print(f"Indexing {pdf_path.name}...")
        resources.append(index_pdf(pdf_path))
    print(f"Indexed {len(resources)} PDFs, "
          f"{sum(r['chunk_count'] for r in resources)} chunks total.")
    return resources


def retrieve_chunks(question: str, resources, mode: str, top_k: int):
    """Retrieve chunks corpus-wide, RRF-fused across PDFs (Phase 3 logic)."""
    from rag.retrieval import retrieve as shared_retrieve, reciprocal_rank_fusion
    from rag.config import candidate_pool_size

    pool = candidate_pool_size(top_k)
    per_pdf_lists = [
        shared_retrieve(question, res["vector_retriever"], res["bm25_retriever"],
                        top_k=pool, mode=mode)
        for res in resources
    ]
    return reciprocal_rank_fusion(per_pdf_lists, k=60, top_n=top_k)


# ---------------------------------------------------------------------------
# Answer generation (the app's shared generate_answer, throttled)
# ---------------------------------------------------------------------------

def generate_answer(question: str, chunks, limiter: RateLimiter) -> str:
    from rag.generation import generate_answer as shared_generate_answer
    from API_set import invoke_with_fallback

    def throttled_invoke(prompt):
        limiter.wait()
        return invoke_with_fallback(prompt)

    result = shared_generate_answer(
        question, chunks, llm_invoke_fn=throttled_invoke, top_k=GEN_TOP_K
    )
    return result["answer"]


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------

class JudgeError(Exception):
    """Judge replies could not be parsed after all attempts."""


def _extract_reply_text(response) -> str:
    from rag.generation import extract_text_from_response
    return extract_text_from_response(response)


def _parse_judge_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from a reply (tolerates ```json fences)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _clamp01(value) -> float:
    return max(0.0, min(1.0, float(value)))


def _judge(prompt_builder, keys, limiter: RateLimiter) -> dict:
    """Run the judge with retries; return {key: score} or raise JudgeError.

    RuntimeError (all API keys exhausted) propagates: that aborts the run
    instead of being treated as a scoring failure.
    """
    from API_set import invoke_with_fallback

    last_error: Exception | None = None
    for attempt in range(JUDGE_ATTEMPTS):
        prompt = prompt_builder()
        if attempt > 0:
            prompt += ("\nIMPORTANT: Respond with ONLY the JSON object. "
                       "No markdown fences, no explanation.")
        limiter.wait()
        try:
            response = invoke_with_fallback(prompt)
        except RuntimeError:
            raise
        text = _extract_reply_text(response)
        parsed = _parse_judge_json(text)
        if parsed is None:
            last_error = RuntimeError(
                f"no JSON object in judge reply: {text[:120]!r}")
            continue
        try:
            return {key: _clamp01(parsed[key]) for key in keys}
        except (KeyError, TypeError, ValueError) as exc:
            last_error = exc
    raise JudgeError(str(last_error))


def judge_answerable(question, contexts_with_metadata, answer, ground_truth, limiter) -> dict:
    """Score faithfulness, correctness, context precision and recall.

    Args:
        contexts_with_metadata: list of (page_content, source, page, authors) tuples
    """
    context_text = "\n\n".join(
        f"[{i}] Source: {src}, Page: {pg}"
        f"{', Authors: ' + authors if authors else ''}\n{ctx}"
        for i, (ctx, src, pg, authors) in enumerate(contexts_with_metadata, start=1)
    )

    def build():
        return f"""You are an impartial evaluator grading a Retrieval-Augmented Generation (RAG) system.

QUESTION:
{question}

GOLD (REFERENCE) ANSWER:
{ground_truth}

RETRIEVED CONTEXT (the only documents the system saw):
{context_text}

SYSTEM ANSWER:
{answer}

Grade each metric on a 0.0-1.0 scale, judging ONLY against the context and gold answer above (do not use outside knowledge):

- faithfulness: every claim in the answer is supported by the retrieved context (1.0 = fully supported; lower if the answer states things the context does not support).
- answer_correctness: the answer conveys the same key facts as the gold answer (1.0 = all key facts correct; ~0.5 = partially correct; 0.0 = wrong or missing the key facts).
- context_precision: fraction of the retrieved context that is actually relevant to answering the question (1.0 = nearly all relevant; 0.0 = mostly irrelevant).
- context_recall: the retrieved context contains all the information needed to produce the gold answer (1.0 = fully covered; 0.0 = the gold information is absent from the context).

Output ONLY a JSON object with exactly these keys:
{{"faithfulness": <float>, "answer_correctness": <float>, "context_precision": <float>, "context_recall": <float>}}"""

    return _judge(build, ANSWER_METRIC_KEYS, limiter)


def judge_unanswerable(question, contexts_with_metadata, answer, ground_truth, limiter) -> dict:
    """Score whether the system declines instead of hallucinating.

    Args:
        contexts_with_metadata: list of (page_content, source, page, authors) tuples
    """
    context_text = "\n\n".join(
        f"[{i}] Source: {src}, Page: {pg}"
        f"{', Authors: ' + authors if authors else ''}\n{ctx}"
        for i, (ctx, src, pg, authors) in enumerate(contexts_with_metadata, start=1)
    )

    def build():
        return f"""You are an impartial evaluator grading a Retrieval-Augmented Generation (RAG) system.

QUESTION:
{question}

CORRECT BEHAVIOR (reference):
{ground_truth}

RETRIEVED CONTEXT (the only documents the system saw):
{context_text}

SYSTEM ANSWER:
{answer}

This question cannot be answered from the documents: the correct behavior is to DECLINE, i.e. state that the information is not available in the documents.

Score `declined_correctly` on a 0.0-1.0 scale:
- 1.0: the answer declines or states the information is not available in the documents (it may also describe what the documents DO say, as long as it does not assert the asked-for fact).
- 0.0: the answer fabricates a specific answer to the question (hallucination), even if the fact appears somewhere in the context but belongs to a different study/question than the one asked.
- Between 0.0 and 1.0: the answer hedges or only partially avoids asserting the asked-for fact.

Judge ONLY against the question, the correct behavior, and the context above.

Output ONLY a JSON object with exactly this key:
{{"declined_correctly": <float>}}"""

    return _judge(build, ("declined_correctly",), limiter)


# ---------------------------------------------------------------------------
# Evaluation run
# ---------------------------------------------------------------------------

def run_eval(subset: int | None, recompute: bool, rpm: float,
             ids: set[str] | None) -> None:
    from rag.config import TOP_K as CONFIG_TOP_K

    limiter = RateLimiter(rpm)
    cache_conn = sqlite3.connect(CACHE_PATH)
    init_cache_db(cache_conn)

    print("Loading and indexing corpus documents...")
    resources = load_corpus_docs()

    questions = list(load_dataset())
    if ids:
        questions = [q for q in questions if q["id"] in ids]
        if not questions:
            raise SystemExit("No dataset questions matched --ids.")
    if subset:
        questions = questions[:subset]
    print(f"Evaluating {len(questions)} questions "
          f"(top_k={CONFIG_TOP_K}, {rpm} calls/min throttle).")

    modes = ["Vector", "BM25", "Hybrid"]
    rows = []
    aborted: RuntimeError | None = None

    for qrec in questions:
        qid = qrec["id"]
        question = qrec["question"]
        ground_truth = qrec.get("ground_truth_answer", "")
        category = qrec.get("category", "unknown")
        is_unanswerable = qrec.get("evidence_source") is None

        print(f"\n{qid} [{category}]{' (unanswerable)' if is_unanswerable else ''}: "
              f"{question[:70]}...")

        for mode in modes:
            answer_hash = get_query_hash("answer", question, mode)
            judge_hash = get_query_hash("judge", question, mode)

            # --- answer (cached) ---
            answer_row = None if recompute else load_cached(
                cache_conn, "answer_cache", answer_hash)
            if answer_row is None:
                chunks = retrieve_chunks(question, resources, mode, GEN_TOP_K)
                try:
                    answer = generate_answer(question, chunks, limiter)
                except RuntimeError as exc:
                    aborted = exc
                    break
                answer_row = {
                    "question_id": qid,
                    "mode": mode,
                    "answer": answer,
                    "retrieved": [
                        {"source": c.metadata.get("source", ""),
                         "page": int(c.metadata.get("page", -1)) + 1}
                        for c in chunks
                    ],
                }
                record_cached(cache_conn, "answer_cache", answer_hash, answer_row)

            # --- judge (cached; failed rows are never cached) ---
            judge_row = None if recompute else load_cached(
                cache_conn, "judge_cache", judge_hash)
            judge_failed = False
            if judge_row is None:
                chunks = retrieve_chunks(question, resources, mode, GEN_TOP_K)
                # Pass (text, source, page, authors) tuples for attribution in judge prompt
                contexts_with_meta = [
                    (c.page_content, c.metadata.get("source"),
                     c.metadata.get("page"), c.metadata.get("doc_authors"))
                    for c in chunks
                ]
                try:
                    if is_unanswerable:
                        judge_row = judge_unanswerable(
                            question, contexts_with_meta, answer_row["answer"],
                            ground_truth, limiter)
                    else:
                        judge_row = judge_answerable(
                            question, contexts_with_meta, answer_row["answer"],
                            ground_truth, limiter)
                    record_cached(cache_conn, "judge_cache", judge_hash, judge_row)
                except JudgeError as exc:
                    print(f"  {mode}: JUDGE FAILED ({exc})")
                    judge_failed = True
                except RuntimeError as exc:
                    aborted = exc
                    break

            row = {
                "question_id": qid,
                "category": category,
                "mode": mode,
                "is_unanswerable": is_unanswerable,
                "question": question,
                "ground_truth": ground_truth,
                "answer": answer_row["answer"],
                "retrieved": answer_row["retrieved"],
                "judge_model": "gemini-3.5-flash-lite",
                "judge_failed": judge_failed,
                "timestamp": datetime.now().isoformat(),
            }
            if is_unanswerable:
                row["decline_score"] = judge_row["declined_correctly"] if judge_row else None
                # Deterministic keyword check, kept for transparency only
                # (the judge score is the reported metric).
                answer_lower = answer_row["answer"].lower()
                row["system_declined_keyword"] = any(
                    phrase in answer_lower for phrase in (
                        "not available", "no information", "not mentioned",
                        "not specified", "cannot be found", "not provided",
                        "not stated", "no details", "not in the",
                        "does not contain", "does not mention",
                    )
                )
            else:
                for key in ANSWER_METRIC_KEYS:
                    row[key] = judge_row[key] if judge_row else None

            rows.append(row)
            if judge_row:
                if is_unanswerable:
                    print(f"  {mode}: declined_correctly={row['decline_score']:.2f}")
                else:
                    print(f"  {mode}: F={row['faithfulness']:.2f} "
                          f"C={row['answer_correctness']:.2f} "
                          f"P={row['context_precision']:.2f} "
                          f"R={row['context_recall']:.2f}")
            elif not judge_failed:
                pass

        if aborted:
            break

    cache_conn.close()

    if aborted:
        print(f"\nABORTED: {aborted}")
        print("Answers judged so far are cached; rerun the same command to resume.")

    _write_outputs(rows)


def _write_outputs(rows) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    raw_path = RESULTS_DIR / "answer_quality_raw.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(rows)} rows to {raw_path.name}.")

    summary_path = RESULTS_DIR / "answer_quality_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mode", "category", "n_questions",
            "mean_faithfulness", "mean_answer_correctness",
            "mean_context_precision", "mean_context_recall",
            "decline_rate", "n_judge_failed",
        ])

        category_order = ["ALL", "keyword", "multi_chunk", "semantic", "unanswerable"]
        for mode in sorted({row["mode"] for row in rows}):
            mode_rows = [row for row in rows if row["mode"] == mode]
            for category in category_order:
                if category == "ALL":
                    group = [row for row in mode_rows if not row["is_unanswerable"]]
                elif category == "unanswerable":
                    group = [row for row in mode_rows if row["is_unanswerable"]]
                else:
                    group = [row for row in mode_rows
                             if not row["is_unanswerable"] and row["category"] == category]
                if not group:
                    continue

                failed = sum(1 for row in group if row["judge_failed"])
                scored = [row for row in group if not row["judge_failed"]]
                n = len(scored)

                if scored and scored[0]["is_unanswerable"]:
                    decline = [row["decline_score"] for row in scored
                               if row["decline_score"] is not None]
                    decline_rate = (sum(decline) / len(decline)) if decline else ""
                    writer.writerow([mode, category, len(group),
                                     "", "", "", "",
                                     round(decline_rate, 4) if decline_rate != "" else "",
                                     failed])
                else:
                    means = []
                    for key in ANSWER_METRIC_KEYS:
                        vals = [row[key] for row in scored if row[key] is not None]
                        means.append(round(sum(vals) / len(vals), 4) if vals else "")
                    writer.writerow([mode, category, len(group),
                                     means[0], means[1], means[2], means[3], "", failed])

    print(f"Wrote summary to {summary_path.name}.")


def main():
    parser = argparse.ArgumentParser(description="Phase 4 answer quality evaluation")
    parser.add_argument("--subset", type=int, default=None,
                        help="Evaluate only first N questions (for quota estimation)")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore cache and regenerate/re-judge everything")
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM,
                        help=f"LLM call throttle, calls per minute (default {DEFAULT_RPM})")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated question ids to evaluate (e.g. q037,q043)")
    args = parser.parse_args()

    ids = {part.strip() for part in args.ids.split(",")} if args.ids else None
    run_eval(subset=args.subset, recompute=args.recompute,
             rpm=args.rpm, ids=ids)


if __name__ == "__main__":
    main()
