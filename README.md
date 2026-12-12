# Hybrid RAG: does hybrid retrieval actually beat vector-only?

A local retrieval-augmented generation system (Chroma dense search + BM25 +
Reciprocal Rank Fusion) over PDFs, with a **measured answer**: a hand-verified
48-question benchmark, a two-stage evaluation (retrieval metrics + LLM-as-judge
answer scoring), and results that back the claim with numbers instead of vibes.

**Headline result** (2 lung-cancer CNN papers, 225 chunks, 48 questions):

- Hybrid retrieval improved **Hit@10 from 83.3% (vector-only) to 91.7%**
  and end-to-end **answer correctness from 64.6% to 68.3%**.
- The margin is real but modest — and on this corpus it is **not a clean win**:
  BM25 is the best single retriever on keyword questions, vector-only wins
  multi-chunk answer correctness, and hybrid never falls below 0.65 on any
  question category.
- All 12 unanswerable questions were correctly refused by every mode
  (100% decline rate, including two trap questions) — no hallucination.

Everything below is reproducible: `python -m eval.run_retrieval_eval` (no LLM
calls) and `python -m eval.run_answer_eval` (LLM-as-judge, cached/resumable)
regenerate every table from `results/`. No number in this README was invented;
each one is traceable to a row in `results/`.

---

## Results

### Setup

| | |
|---|---|
| **Corpus** | 2 PDFs in `docs/corpus/`: Klangbunrueang et al. (MDPI Informatics, 145 chunks) and Shatnawi et al. (Intelligence-Based Medicine, 80 chunks) — 225 chunks total |
| **Dataset** | 48 hand-verified questions in `eval/dataset.jsonl`: 12 keyword / 12 semantic / 12 multi-chunk / 12 unanswerable, each with gold answer + evidence (source, page) |
| **Retrieval modes** | Vector (Chroma, local Qwen3-Embedding-0.6B, 1024-dim) · BM25 (rank-bm25, lowercased + punctuation-stripped tokens) · Hybrid (RRF, k=60, equal candidate pools) |
| **Generation** | Gemini (`gemini-3.5-flash-lite`) with 3-key failover; top-5 chunks per answer |
| **Judge** | Single-call LLM-as-judge rubric per (question, mode) — 144 judge calls total, 0 failures. RAGAS was rejected: it needs an OpenAI key by default and 10–30 judge calls per row (thousands of calls for 144 rows on a free tier); the rubric judge mirrors RAGAS's metric definitions at 1 call per row |
| **Metrics** | Retrieval: Hit@K, Recall@K, MRR (evidence = unique (source, page) tuples). Answer: faithfulness, answer correctness, context precision, context recall (0–1 scale); unanswerable rows get a decline score (1.0 = correctly refused) |

### Retrieval (36 answerable questions, K ∈ {3, 5, 10})

Hit@K = fraction of questions with at least one ground-truth (source, page)
chunk in the top K. Unanswerable questions are excluded (no evidence exists to
retrieve).

| Mode | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR@10 |
|------|-------|-------|--------|-----------|--------|
| Vector | 0.694 | 0.778 | 0.833 | 0.769 | 0.532 |
| BM25 | 0.694 | 0.750 | 0.833 | 0.759 | **0.573** |
| **Hybrid** | **0.722** | **0.806** | **0.917** | **0.875** | 0.553 |

Hit@5 by question type:

| Mode | keyword | semantic | multi_chunk |
|------|---------|----------|-------------|
| Vector | 0.667 | **0.833** | 0.833 |
| BM25 | 0.667 | 0.750 | 0.833 |
| **Hybrid** | **0.667** | **0.833** | **0.917** |

Full per-K numbers: `results/retrieval_summary.csv`; every raw row:
`results/retrieval_raw.jsonl` (324 rows).

### Answer quality (48 questions × 3 modes, LLM-as-judge)

Mean judge scores over the 36 answerable questions (12 unanswerable rows score
decline only). All 144 rows judged, 0 judge failures.

| Mode | Faithfulness | Answer correctness | Context precision | Context recall | Decline rate |
|------|--------------|--------------------|-------------------|----------------|--------------|
| Vector | 1.000 | 0.646 | 0.380 | 0.726 | 1.000 |
| BM25 | 0.994 | 0.657 | 0.347 | 0.744 | 1.000 |
| **Hybrid** | **1.000** | **0.683** | **0.443** | **0.853** | **1.000** |

Answer correctness by question type:

| Mode | keyword | multi_chunk | semantic |
|------|---------|-------------|----------|
| Vector | 0.500 | **0.767** | 0.671 |
| BM25 | **0.733** | 0.646 | 0.592 |
| **Hybrid** | 0.650 | 0.704 | **0.696** |

Full breakdown: `results/answer_quality_summary.csv`; every judged answer with
its scores: `results/answer_quality_raw.jsonl` (144 rows).

### Honest takeaways

1. **Hybrid wins the end-to-end comparison, but the margin is modest.** It has
   the best Hit@K at every K and the best answer correctness (0.683), context
   precision (0.443) and context recall (0.853), with perfect faithfulness. But
   68.3% vs 64.6% on 36 questions is a few questions' worth of difference, not
   a transformation.
2. **Where hybrid did NOT help.** BM25 is the best single retriever on keyword
   questions (answer correctness 0.733 vs hybrid's 0.650; best MRR overall,
   0.573) — exact terms rank highest with a keyword index, and on this corpus
   the question vocabulary matches the paper vocabulary closely. Vector-only
   wins multi-chunk answer correctness (0.767 vs hybrid's 0.704) even though
   hybrid retrieves those chunks best (Hit@5 0.917). Hybrid's value is the
   floor, not the ceiling: it never drops below 0.65 correctness on any
   category, while each single mode has a 0.50–0.59 hole.
3. **The biggest engineering win was not the fusion — it was document
   attribution.** The first full run declined ~24/36 answerable questions
   ("information not available") because questions reference papers by author
   ("according to the Klangbunrueang paper") but the context never contained
   author names. Stamping the first author (`doc_authors`) on every chunk and
   showing `[Source, Page, Authors]` in the prompt fixed it: correctness rose
   from ~0.33–0.41 to 0.65–0.68 across all modes, and hybrid's semantic
   correctness went 0.13 → 0.70. Root-caused with a controlled 5-variant
   experiment, fixed in `ingest.py`.
4. **The system does not hallucinate on missing evidence.** All 12
   unanswerable questions were refused by every mode (decline rate 1.0),
   including two traps: q043 asks about EfficientNetB0 *in the wrong paper*
   (its paragraph appears in the other paper and does get retrieved) and q048
   asks how the Shatnawi study was funded (the other paper's funding statement
   is similar). Both correctly declined, score 1.0.
5. **Residual false declines are mostly retrieval misses, and one is
   generation.** 8–12 answerable questions still decline per mode. For most,
   the judge scored context recall < 1.0 — the evidence chunk was not in the
   top 5 (e.g. q004: no mode retrieved the Shatnawi abstract page; the
   README previously called this a generation bug, but the raw rows show the
   evidence page was never retrieved). One exception is q019 (hybrid): the
   judge scored context recall 1.0 yet the model still declined — a
   generation-side miss. A reranker or larger K would address the retrieval
   half; that is future work.

---

## Architecture

```
PDF ──► PyPDFLoader ──► RecursiveCharacterTextSplitter (1000 / 100)
                              │
                              ▼
              ┌─── content-hashed collection (hybrid_qwen3_m2_<hash>)
              │         local Qwen3-Embedding-0.6B (1024-dim, fp16 CUDA)
              ▼                                            ▼
        Chroma (dense)                              BM25 index
        retriever (k=20)                          (token-list preprocess)
              │                                            │
              └──────────► retrieve()  ◄───────────────────┘
                     equal candidate pools: max(top_k*2, 10)
                              │
                              ▼
                 Hybrid: Reciprocal Rank Fusion (k=60)
                              │
                              ▼
            Gemini answer (3-key failover) ──► citations [Source, Page, Authors]
```

One shared code path: the Streamlit app, the CLI and both evaluation harnesses
all call `rag.retrieval.retrieve()` and `rag.ingest.index_pdf()` — what is
evaluated is exactly what the app runs.

**Fairness details**

- Both retrievers fetch the same candidate pool (`max(top_k*2, 10)`) before
  fusion; every mode returns exactly `top_k` chunks.
- In multi-document evaluation, per-PDF ranked lists are fused with RRF across
  PDFs, so no document gets a head-of-queue advantage.
- BM25 tokens are lowercased and punctuation-stripped (a token **list** — a
  string return silently breaks BM25 to char-level tokens).
- Underlying retrievers are sized `k=20` so top-K up to 10 always returns
  exactly K chunks.
- Content-hashed collections (`hybrid_qwen3_m2_<hash>`) mean two different
  PDFs can never poison each other's index, and a partial/interrupted index
  (stored count ≠ expected chunk count) is rebuilt instead of silently
  retrieved from.
- `doc_authors` (first author, extracted from page 1) is stamped on every
  chunk so the generator can resolve "according to the X paper" questions.

---

## Demo

The app compares Vector RAG and Hybrid RAG side by side on the same question,
each answer with its own cited source chunks and page numbers.

*(demo GIF placeholder — record the app answering a question at slider 5 and
drop it here)*

```bash
cd D:\Hybrid_RAG
streamlit run src/rag/streamlit_app.py
# → http://localhost:8501  (upload a PDF → Process document → ask a question)
```

---

## Usage

**Streamlit app** — upload a PDF, click "Process document", ask questions,
compare Vector vs Hybrid answers with citations. Slider sets retrieved chunks
per system (1–10).

**CLI:**

```bash
.venv/Scripts/python.exe -m rag.cli ingest -p docs/penguin.pdf
.venv/Scripts/python.exe -m rag.cli ask -q "your question"
```

**Evaluation (reproduces every number in this README):**

```bash
# Retrieval metrics — no LLM calls, cached/resumable
.venv/Scripts/python.exe -m eval.run_retrieval_eval

# Answer quality — LLM-as-judge, uses Gemini quota, cached/resumable
.venv/Scripts/python.exe -m eval.run_answer_eval            # full run
.venv/Scripts/python.exe -m eval.run_answer_eval --subset 10  # quota estimate first
.venv/Scripts/python.exe -m eval.run_answer_eval --ids q043,q048 --recompute
```

Both harnesses cache every LLM call in `evaluation_cache.db` with
version-keyed entries (`CACHE_VERSION`), throttle requests (`--rpm`), rotate
across 3 Gemini keys on quota errors, and can resume after interruption.
Failed judge parses are never cached, so they retry on the next run.

**Output files:**

| File | Purpose |
|------|---------|
| `results/retrieval_raw.jsonl` | 324 rows: 36 questions × 3 modes × 3 K |
| `results/retrieval_summary.csv` | Mean Hit@K / Recall@K / MRR + per-category rows |
| `results/answer_quality_raw.jsonl` | 144 rows: judged answers + scores |
| `results/answer_quality_summary.csv` | Mean judge metrics + decline rate per mode/category |
| `evaluation_cache.db` | Versioned SQLite cache (retrieval + answer + judge tables) |

---

## Project structure

```
Hybrid_RAG/
├── API_set.py                  # Local Qwen3 embeddings + Gemini key failover (LLM only)
├── src/rag/
│   ├── config.py               # CHUNK_SIZE, TOP_K, RRF_K, candidate_pool_size, RETRIEVER_K
│   ├── ingest.py               # Shared ingestion: index_pdf(), doc_authors, BM25 tokenizer
│   ├── retrieval.py            # SHARED retrieve(): Vector/BM25/Hybrid + RRF
│   ├── generation.py           # format_context ([Source, Page, Authors]), build_prompt
│   ├── cache.py                # SQLite cache utilities
│   ├── evaluation.py           # Loads/aggregates results/answer_quality_*
│   ├── cli.py                  # rag ingest / rag ask
│   ├── streamlit_app.py        # Streamlit UI
│   └── streamlit_backend.py    # Thin wrapper: shared ingest/retrieve + Gemini answers
├── docs/corpus/                # Benchmark corpus (2 lung-cancer CNN papers)
├── eval/
│   ├── dataset.jsonl           # 48 hand-verified questions
│   ├── run_retrieval_eval.py   # Phase 3 harness (Hit@K / Recall@K / MRR)
│   ├── run_answer_eval.py      # Phase 4 harness (LLM-as-judge)
│   └── source_extracts/        # Page-by-page plain text for hand verification
├── results/                    # Evaluation output (raw + summary)
└── LocalVector/                # ChromaDB storage (hybrid_qwen3_m2_<hash> collections)
```

## Configuration (`src/rag/config.py`)

| Constant | Value | Purpose |
|----------|-------|---------|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 100 | Chunking |
| `TOP_K` | 5 | Default retrieved chunks |
| `MAX_TOP_K` | 10 | Largest top-K the UI slider allows |
| `RRF_K` | 60 | RRF smoothing parameter |
| `RETRIEVER_K` | 20 | Underlying retriever size (covers max candidate pool) |
| `candidate_pool_size(top_k)` | max(top_k·2, 10) | Candidates each retriever fetches before fusion |
| `EMBEDDING_MODEL` | Qwen/Qwen3-Embedding-0.6B | Local embeddings (1024-dim, no quota) |

## Requirements

- Python 3.13 (`.venv` with CUDA torch; embeddings run on GPU fp16 ~1.2 GB
  VRAM or CPU — set `EMBED_DEVICE=cpu` in `.env` to force CPU)
- `GEMINI_API_KEY_1/2/3` in `.env` (answer generation + judge only;
  embeddings are local — first run downloads the ~1.2 GB Qwen3 model)

## Known limitations

- Only 2 documents / 48 questions — directional, not statistically strong;
  margins are within a few questions' worth of difference
- Single-call judge (no second-opinion pass); judge = `gemini-3.5-flash-lite`
- Residual false declines on 8–12/36 answerable questions per mode (see
  takeaway 5)
- No chat-history persistence across sessions; BM25 has no stemming
- Reranker / chunk-size / RRF-k ablations not yet run (future work)
