#!/usr/bin/env python3
"""Phase 3: Retrieval evaluation (cheap, no LLM judge).

Computes Hit@K, Recall@K, and MRR for Vector, BM25 and Hybrid modes.
Results are cached in evaluation_cache.db and written to results/.
Resumable: queries already evaluated are loaded from cache.

Usage:
    python -m eval.run_retrieval_eval [--subset N] [--recompute]
"""
from __future__ import annotations
import argparse
import sqlite3
import json
import hashlib
import csv
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Iterable
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_PATH = PROJECT_ROOT / "evaluation_cache.db"
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.jsonl"

# Evaluation config
K_VALUES = [3, 5, 10]

# Bump when retrieval/scoring logic changes so old cached rows are never
# silently reused (the cache key does not detect code changes otherwise).
CACHE_VERSION = "v3_unique_tuple_recall_skip_unanswerable"


@dataclass
class HitRecall:
    """Hit@K and Recall@K for a single (mode, question) pair."""
    hit: dict[int, float]   # {k: 1.0 or 0.0}
    recall: dict[int, float]  # {k: fraction}
    mrr: float  # mean reciprocal rank


def _compute_metrics(retrieved_docs, evidence_sources, evidence_pages, k_values):
    """Compute Hit@K, Recall@K, MRR for each k.

    Args:
        retrieved_docs: list of Document objects from the retriever
        evidence_sources: list of filenames that constitute the ground-truth evidence
        evidence_pages: list of page numbers (1-based) for each evidence source
        k_values: list of K values to compute metrics for

    Returns:
        HitRecall dataclass with metrics for each K.
    """
    hit = {k: 0.0 for k in k_values}
    recall = {k: 0.0 for k in k_values}
    mrr = 0.0

    # Ground-truth set: (source, page) tuples
    gt_set = set()
    for src, pg in zip(evidence_sources, evidence_pages):
        gt_set.add((str(src), int(pg)))

    if not gt_set:
        # Unanswerable case
        return HitRecall(hit=hit, recall=recall, mrr=0.0)

    # Build retrieved set (source, page) tuples
    retrieved_set = []
    for doc in retrieved_docs:
        src = doc.metadata.get("source", "")
        pg = doc.metadata.get("page", 0)
        try:
            pg = int(pg) + 1  # convert 0-based to 1-based
        except (TypeError, ValueError):
            pg = 0
        retrieved_set.append((str(src), pg))

    # Compute hit and recall at each K
    for k in k_values:
        top_k_docs = retrieved_set[:k]
        # Count UNIQUE ground-truth tuples found: three chunks from the
        # same evidence page are one hit, not three (recall must stay <= 1).
        gt_found = len(set(top_k_docs) & gt_set)
        hit[k] = 1.0 if gt_found > 0 else 0.0
        recall[k] = gt_found / len(gt_set) if len(gt_set) > 0 else 0.0

    # MRR: reciprocal rank of first ground-truth hit
    for i, (src, pg) in enumerate(retrieved_set, start=1):
        if (src, pg) in gt_set:
            mrr = 1.0 / i
            break
    else:
        mrr = 0.0

    return HitRecall(hit=hit, recall=recall, mrr=mrr)


def _query_hash(question: str, mode: str, top_k: int) -> str:
    """Cache key for a (question, mode, top_k, logic-version) tuple."""
    h = hashlib.md5((CACHE_VERSION + "|" + question + "|" + mode + "|" + str(top_k)).encode())
    return h.hexdigest()


def load_dataset():
    """Load dataset.jsonl, yielding records one at a time."""
    with open(DATASET_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_corpus_docs():
    """Load and index every corpus PDF into ONE shared retrieval space.

    Indexing each PDF separately and concatenating results would bias the
    comparison: the first PDF's chunks would always outrank the second's
    regardless of relevance. Instead we merge the per-PDF retrievers and
    retrieve across all documents, so every mode competes over the same
    corpus. Phase 1 requirement: one shared index with (source, page)
    metadata on every chunk.
    """
    from rag.ingest import index_pdf
    corpus_dir = PROJECT_ROOT / "docs" / "corpus"

    pdf_paths = sorted(corpus_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {corpus_dir}")

    resources = []
    for pdf_path in pdf_paths:
        print(f"Indexing {pdf_path.name}...")
        res = index_pdf(pdf_path)
        resources.append(res)
    print(f"Indexed {len(resources)} PDFs, "
          f"{sum(r['chunk_count'] for r in resources)} chunks total.")
    return resources


def retrieve_chunks(question, resources, mode: str, top_k: int):
    """Retrieve chunks across the WHOLE corpus, rank-fused across PDFs.

    Each PDF's retriever list is relevance-ordered within that PDF, so
    simple concatenation would always favour the first PDF. Instead the
    per-PDF lists are fused with Reciprocal Rank Fusion: a chunk's rank in
    its own PDF's list is what matters, and no PDF gets a head-of-queue
    advantage. Every mode is fused the same way, so the comparison stays
    fair.
    """
    from rag.retrieval import retrieve as shared_retrieve, reciprocal_rank_fusion
    from rag.config import candidate_pool_size

    pool = candidate_pool_size(top_k)
    per_pdf_lists = []

    for res in resources:
        chunks = shared_retrieve(
            question,
            res["vector_retriever"],
            res["bm25_retriever"],
            top_k=pool,
            mode=mode,
        )
        per_pdf_lists.append(chunks)

    # RRF across PDFs treats each per-PDF list as one ranked voter, then
    # the fused ranking is cut to top_k.
    return reciprocal_rank_fusion(per_pdf_lists, k=60, top_n=top_k)


def record_metric(cache_conn, query_hash, mode, top_k, metrics_dict, question_id):
    """Store metrics in cache DB."""
    cur = cache_conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO retrieval_cache (query_hash, mode, top_k, results_json) VALUES (?, ?, ?, ?)",
        (query_hash, mode, top_k, json.dumps(metrics_dict)),
    )
    cache_conn.commit()


def load_cached_metrics(cache_conn, query_hash, mode, top_k):
    """Try to load a metric tuple from the cache. Returns None if not cached."""
    cur = cache_conn.cursor()
    cur.execute(
        "SELECT results_json FROM retrieval_cache WHERE query_hash=? AND mode=? AND top_k=?",
        (query_hash, mode, top_k),
    )
    row = cur.fetchone()
    if row:
        return json.loads(row[0])
    return None


def run_eval(subset: int | None = None, recompute: bool = False):
    """Run the full retrieval evaluation."""
    cache_conn = sqlite3.connect(CACHE_PATH)

    # Ensure table exists
    cache_conn.execute(
        """CREATE TABLE IF NOT EXISTS retrieval_cache (
            query_hash TEXT PRIMARY KEY,
            mode TEXT,
            top_k INT,
            results_json TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    cache_conn.commit()

    # Load corpus
    print("Loading and indexing corpus documents...")
    resources = load_corpus_docs()
    print(f"Indexed {len(resources)} PDFs.")

    # Load dataset
    questions = list(load_dataset())
    if subset:
        questions = questions[:subset]
    print(f"Evaluating {len(questions)} questions.")

    modes = ["Vector", "BM25", "Hybrid"]

    # Store raw results
    raw_results = []
    summary_rows = []

    for qrec in questions:
        qid = qrec["id"]
        question = qrec["question"]
        ev_sources = qrec.get("evidence_source")
        ev_pages = qrec.get("evidence_page")
        category = qrec.get("category", "unknown")

        if ev_sources is None:
            # Unanswerable question: no evidence exists to retrieve, so all
            # retrieval metrics are undefined for it. These questions are
            # scored in Phase 4 (does the system decline?); skip here.
            continue
        elif isinstance(ev_sources, str):
            ev_sources = [ev_sources]
            ev_pages = [ev_pages]

        for mode in modes:
            for k in K_VALUES:
                h = _query_hash(question, mode, k)

                # Metrics for this (question, mode) are computed once over
                # all K values together and cached under each k.
                cached = None
                if not recompute:
                    cached = load_cached_metrics(cache_conn, h, mode, k)

                if cached:
                    row = cached
                else:
                    chunks = retrieve_chunks(question, resources, mode, k)
                    metrics = _compute_metrics(
                        chunks, ev_sources, ev_pages, K_VALUES
                    )
                    # Store dict keys as strings so a cached row (JSON turns
                    # int keys into strings) and a fresh row look identical.
                    row = {
                        "question_id": qid,
                        "mode": mode,
                        "k": k,
                        "hit": {str(kk): v for kk, v in metrics.hit.items()},
                        "recall": {str(kk): v for kk, v in metrics.recall.items()},
                        "mrr": metrics.mrr,
                    }
                    record_metric(cache_conn, h, mode, k, row, qid)

                raw_results.append({
                    "question_id": row["question_id"],
                    "mode": row["mode"],
                    "k": row["k"],
                    "hit": row["hit"][str(k)],
                    "recall": row["recall"][str(k)],
                    "mrr": row["mrr"],
                    "category": category,
                    "timestamp": datetime.now().isoformat(),
                })


    # Write raw results
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "retrieval_raw.jsonl", "w", encoding="utf-8") as f:
        for row in raw_results:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(raw_results)} raw results.")

    # Write summary CSV
    summary_by_mode_k = {}
    for row in raw_results:
        key = (row["mode"], row["k"])
        if key not in summary_by_mode_k:
            summary_by_mode_k[key] = {"hit": [], "recall": [], "mrr": []}
        summary_by_mode_k[key]["hit"].append(row["hit"])
        summary_by_mode_k[key]["recall"].append(row["recall"])
        summary_by_mode_k[key]["mrr"].append(row["mrr"])

    with open(RESULTS_DIR / "retrieval_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "k", "mean_hit", "mean_recall", "mean_mrr", "n_questions"])
        for (mode, k), data in sorted(summary_by_mode_k.items()):
            n = len(data["hit"])
            writer.writerow([
                mode, k,
                round(sum(data["hit"]) / n, 4),
                round(sum(data["recall"]) / n, 4),
                round(sum(data["mrr"]) / n, 4),
                n,
            ])

        # Overall row
        all_hit = [r["hit"] for r in raw_results]
        all_rec = [r["recall"] for r in raw_results]
        all_mrr = [r["mrr"] for r in raw_results]
        n = len(raw_results)
        writer.writerow([
            "OVERALL", "",
            round(sum(all_hit) / n, 4),
            round(sum(all_rec) / n, 4),
            round(sum(all_mrr) / n, 4),
            n,
        ])

        # Per-category row
        # Categories actually present in the raw results (unanswerable is
        # excluded above, so it would otherwise produce an empty row).
        for cat in sorted({r["category"] for r in raw_results}):
            cat_rows = [r for r in raw_results if r["category"] == cat]
            if cat_rows:
                n = len(cat_rows)
                writer.writerow([
                    f"OVERALL_{cat}", "",
                    round(sum(r["hit"] for r in cat_rows) / n, 4),
                    round(sum(r["recall"] for r in cat_rows) / n, 4),
                    round(sum(r["mrr"] for r in cat_rows) / n, 4),
                    n,
                ])

    print(f"Wrote summary to retrieval_summary.csv")
    cache_conn.close()

    return raw_results


def main():
    parser = argparse.ArgumentParser(description="Phase 3 retrieval evaluation")
    parser.add_argument("--subset", type=int, default=None,
                        help="Evaluate only first N questions")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore cache and re-run all queries")
    args = parser.parse_args()

    run_eval(subset=args.subset, recompute=args.recompute)


if __name__ == "__main__":
    main()