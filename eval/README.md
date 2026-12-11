# Evaluation dataset

`dataset.jsonl` — 48 questions over the two corpus PDFs in `docs/corpus/`.

## Fields

| Field | Type | Meaning |
|-------|------|---------|
| `id` | str | `q001` … `q048`, unique |
| `question` | str | The query |
| `ground_truth_answer` | str | Verified answer text |
| `evidence_source` | str \| list \| null | Filename(s) in `docs/corpus/` where the evidence lives. `null` for `unanswerable` items. A list for `multi_chunk` items. |
| `evidence_page` | int \| list \| null | **1-based** PDF page number(s), same convention the app displays. `null` for `unanswerable`. |
| `category` | str | `keyword` \| `semantic` \| `multi_chunk` \| `unanswerable` |
| `needs_review` | bool | `true` until hand-verified |
| `notes` | str | Reviewer hints (cross-references, traps, known paper inconsistencies) |

## Counts

12 / 12 / 12 / 12 (keyword / semantic / multi_chunk / unanswerable).

## How to verify by hand

Page-by-page plain-text extractions of both PDFs are in `source_extracts/`
(generated with pypdf). Each file has `===== PAGE N =====` markers where N is
the same 1-based page the dataset and the app use, so you can jump straight to
`evidence_page` and check the answer against the surrounding text.

Every evidence page claim was already machine-checked (50 probe phrases, all
found on their claimed pages), so review effort is best spent on:

- **q032** — the Shatnawi paper is internally inconsistent about its split
  (Table 1: 70/20/10 with 613/315/72 vs. text: "70% training, 30% evaluation").
  The ground truth reports both.
- **q043, q047, q048** — deliberate "trap" questions: the answer exists but in
  the *other* paper (EfficientNetB0 epochs, funding statement) or as a general
  statistic that is not dataset-specific (6%/82% survival figures).
- **q036** — the source paper's own Figure 1 oddity (the "Normal" case shows a
  nodule) is preserved in the ground truth.

## Question-type intent

- `keyword` — exact terms/numbers; BM25 should retrieve the evidence.
- `semantic` — paraphrased/conceptual; dense vectors should retrieve it.
- `multi_chunk` — answer needs 2+ chunks or pages (sometimes across papers);
  tests whether fusion helps.
- `unanswerable` — not in the documents; the system should decline rather
  than hallucinate. Evidence fields are `null` by design.

## Running Phase 3 evaluation

```bash
cd D:\Hybrid_RAG
.venv/Scripts/python.exe -m eval.run_retrieval_eval
```

### Metrics computed

For every (question, mode, k) triple:

- **Hit@K** – 1 if at least one ground-truth (source, page) tuple lies in top-K
- **Recall@K** – fraction of ground-truth tuples found in top-K  
- **MRR** – reciprocal rank of first ground-truth hit, else 0.0

Evaluated at k=3, 5, 10 for Vector, BM25, Hybrid.

### Corpus-wide fairness

Both corpus PDFs are indexed into their own content-hashed Chroma collection
(via the shared `rag.ingest.index_pdf`), but **retrieval runs corpus-wide**:
each mode fetches `candidate_pool_size(top_k)` candidates per PDF through the
same shared `rag.retrieval.retrieve()`, merges them, and cuts to top-K. No
mode gets a per-PDF ordering advantage, and every mode returns exactly top-K
chunks. Retriever `k` is sized to `candidate_pool_size(MAX_TOP_K)=20` so the
underlying indexes can always supply a full candidate pool.

### Output files

```
results/
├── retrieval_raw.jsonl   # one line per (qid, mode, k) tuple
└── retrieval_summary.csv # mean Hit, Recall, MRR per mode+k + overall + per-category
```

### Caching

Results are cached in `evaluation_cache.db` keyed by (question, mode, k);
interrupted runs resume from cache. Rerun with `--subset N` to evaluate only
the first N questions. Use `--recompute` to ignore cache.
