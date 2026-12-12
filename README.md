# Hybrid RAG System

## Project Overview

A local retrieval-augmented generation system that combines **dense vector search (Chroma)** and **BM25 keyword search** with **Reciprocal Rank Fusion (RRF)** for improved document retrieval. The system uses **local Qwen3 embeddings** (no API keys required for embeddings) with Gemini for answer generation, and is accessible via a Streamlit UI application.

---

## Current Project State

### ✅ COMPLETED FEATURES

| Feature | Implementation | Status |
|---------|----------------|--------|
| PDF Upload Handler | `streamlit_backend.py:load_document()` | ✅ Complete |
| Chunking | `RecursiveCharacterTextSplitter` with 1000 chars/100 overlap | ✅ Complete |
| **Vector Store** | Chroma with **local Qwen3-Embedding-0.6B** | ✅ Complete |
| BM25 Index | `BM25Retriever` | ✅ Complete |
| Hybrid Retrieval | RRF fusion (k=60) | ✅ Complete |
| Answer Generation | `streamlit_backend.py:generate_answer()` with Gemini LLM | ✅ Complete |
| Gemini API Failover | 3-key rotation in `API_set.py` | ✅ Complete |
| Citation Display | Page numbers with source IDs | ✅ Complete |
| Side-by-Side Comparison | Vector vs Hybrid display | ✅ Complete |
| Chat History | Conversation context preservation | ✅ Complete |
| **Local Embeddings** | Qwen3-Embedding-0.6B (no quota limits) | ✅ Complete |

### Architecture Change: Local Embeddings (Qwen3)

**Prior to embedding model migration:**
- Vector store used **Gemini embeddings** (API keys required, free-tier quota limits)
- `API_set.py` managed 3 Gemini API keys with failover for both embeddings and LLM calls

**Current state (post-migration):**
- **Vector store now uses local `Qwen/Qwen3-Embedding-0.6B`** via sentence-transformers
- Embeddings generated locally on GPU (fp16, ~1.2 GB VRAM) or CPU
- **No API key/quota limits for embeddings** - only Gemini LLM calls use API keys
- Collection name changed to `hybrid_qwen3` (1024-dim vs old Gemini 3072-dim)
- `API_set.py` now contains `LocalQwenEmbeddings` class with lazy-loaded `sentence_transformers`

### Files Requiring Review/Suggestions

| File | Purpose | Notes |
|------|---------|-------|
| `src/rag/evaluation.py` | Loads/aggregates answer-quality results | ✅ Rewritten in Phase 4 (real metrics; old placeholder metrics removed)

---

## Project Structure

```
Hybrid_RAG/
├── .env                    # Gemini API keys (GEMINI_API_KEY_1/2/3) + optional EMBED_DEVICE=cpu
├── API_set.py              # Local Qwen3 embeddings + Gemini key failover (LLM only)
├── pyproject.toml          # Python dependencies
├── requirements.txt        # Legacy requirements list
├── README.md               # This file
│
├── src/
│   └── rag/
│       ├── __init__.py          # Package initialization
│       ├── config.py            # Configuration constants (TOP_K, RETRIEVER_K, pools)
│       ├── ingest.py            # Shared ingestion: index_pdf(), BM25 tokenizer, hash collections
│       ├── retrieval.py         # SHARED retrieve(): Vector/BM25/Hybrid + RRF
│       ├── generation.py        # Prompt building & answer extraction
│       ├── cache.py             # SQLite caching utilities
│       ├── evaluation.py        # Phase 4 answer-quality aggregation (loads results/)
│       ├── cli.py               # Command-line interface
│       ├── streamlit_app.py     # Streamlit UI
│       └── streamlit_backend.py # Thin wrapper: shared ingest/retrieve + Gemini answers
│
├── docs/
│   ├── penguin.pdf              # Sample PDF for testing
│   └── corpus/                    # Benchmark corpus (Phase 2 PDFs)
│       ├── AI-Powered_Lung_Cancer_Detection.pdf
│       └── Deep_learning_based_lung_cancer_diagnosis.pdf
│
├── eval/                         # Evaluation scripts and dataset
│   ├── dataset.jsonl            # 48 questions (12×4 categories) with evidence pages
│   ├── source_extracts/           # Page-by-page plain text for hand verification
│   ├── README.md                  # Dataset docs + harness instructions
│   ├── run_retrieval_eval.py    # Phase 3 harness (Hit@K / Recall@K / MRR)
│   └── run_answer_eval.py       # Phase 4 harness (LLM-as-judge answer quality)
│
├── results/                       # Evaluation output directory
│   ├── retrieval_raw.jsonl      # 324 rows: 36 answerable × 3 modes × 3 K
│   ├── retrieval_summary.csv     # Mean metrics + per-category breakdown
│   ├── answer_quality_raw.jsonl # 144 rows: 48 questions × 3 modes (judge scores + answers)
│   └── answer_quality_summary.csv # Mean judge metrics + decline rate per mode/category
│
├── evaluation_cache.db           # SQLite cache, versioned keys (resumable runs)
│
├── LocalVector/                 # ChromaDB storage (hybrid_qwen3_<hash> collections)
└── .venv/                      # Virtual environment (Python 3.13, CUDA torch)
```

---

## User-Facing Features

### PDF Processing & Indexing
- Drag-and-drop PDF upload via Streamlit interface
- Automatic document splitting into optimal-sized chunks (1000 chars with 100 char overlap)
- Dual index creation: Vector store (Chroma) + BM25 index

### Hybrid Retrieval Modes
1. **Vector Search Only** - Semantic similarity search using local Qwen3 embeddings
2. **BM25 Search Only** - Traditional keyword-based text search  
3. **Hybrid Search** - Combined results using Reciprocal Rank Fusion (k=60)

### Interactive Q&A
- Natural language queries via chat interface
- Context-aware answers with conversation history
- Citation-backed responses with page numbers
- Expandable source snippets for verification

### Reliability Features
- **Gemini API Failover** - Automatic rotation across 3 Gemini API keys for LLM calls
- **Local Qwen3 Embeddings** - No quota limits for vector embeddings
- **Content-Hashed Collections** - Identical PDFs reuse existing embeddings
- **Fair Candidate Pools** - Both Vector and BM25 fetch equal candidates before fusion

### Comparison View
- Side-by-side Vector RAG vs Hybrid RAG outputs
- Separate source document displays for each system

---

## UI Application Usage

```bash
cd D:\Hybrid_RAG
streamlit run src/rag/streamlit_app.py
```

Navigate to `http://localhost:8501`

**Workflow:**
1. Upload PDF in sidebar
2. Click "Process document" 
3. Type question in chat input
4. View Vector RAG vs Hybrid RAG comparison

---

## Core Module Documentation

### `API_set.py` - Embedding & API Management
- **`LocalQwenEmbeddings`** - Local Qwen3-Embedding-0.6B model (no API keys, no quota limits)
- **`invoke_with_fallback()`** - LLM calls to Gemini with automatic key rotation
- **`get_local_embeddings()`** - Cached singleton for efficient embedding reuse
- **`create_embeddings_with_failover()`** - Backward-compatible name (now just calls local embeddings)

### `streamlit_backend.py` - Backend Logic (THIN WRAPPER)
- Re-exports `load_document` = `ingest.index_pdf()` (one shared ingestion path)
- `generate_answer()` - Gemini LLM prompt with 1-based pages (`_display_page`)
  and chat history that reads both message shapes (`assistant_answer` key;
  Hybrid's answer is the history turn for BOTH systems, keeping the
  comparison fair — fixes the old 2nd-question KeyError)
- No duplicated retrieval code: `retrieve()` comes from `retrieval.py`

### `retrieval.py` - Core Retrieval Logic (SHARED, single source of truth)
- `retrieve()` - Vector/BM25/Hybrid via fair candidate pools; every mode
  returns exactly `top_k` chunks (used by app, CLI and eval harness)
- `reciprocal_rank_fusion()` - RRF algorithm implementation
- `RetrieverManager` / `hybrid_retrieval()` - convenience wrappers

### `ingest.py` - Shared Ingestion (single source of truth)
- `index_pdf()` - load → chunk → embed (Qwen3) → Chroma (`hybrid_qwen3_m2_<hash>`
  collection, partial-index rebuild) → BM25; source metadata = real filename,
  `doc_authors` = first author extracted from page 1
- `_extract_doc_authors()` - first-author from page 1 (MDPI "Citation: X," /
  Elsevier byline); lets the LLM resolve "according to the X paper" questions
- `_bm25_preprocess()` - lowercase + punctuation strip, returns a token LIST
  (a string return silently breaks BM25 to char-level tokens)
- `get_retrievers()` - retrievers built with `k=RETRIEVER_K` (20) so top-K
  up to 10 always returns exactly K chunks
- `initialize_ingestion_pipeline()` - backward-compatible CLI wrapper

### `generation.py` - Answer Generation (SHARED)
- `format_context()` - Formats retrieved chunks for prompt with source
  attribution (`[Source, Page, Authors]`), configurable `top_n`
- `build_prompt()` - Builds RAG prompt
- `extract_text_from_response()` - Handles Gemini response formats
- `generate_answer()` - Full answer generation with configurable top_k

### `streamlit_app.py` - UI Components
- Sidebar: PDF upload, settings, document metadata
- Main: Hero title, info panels
- Chat interface: `st.chat_message` for user/assistant
- Comparison view: Two-column split with expanders

---

## Configuration (`config.py`)

| Constant | Value | Purpose |
|----------|-------|---------|
| `CHUNK_SIZE` | 1000 | Chunks are ~1000 characters |
| `CHUNK_OVERLAP` | 100 | 100 character overlap between chunks |
| `TOP_K` | 5 | Default retrieve top 5 chunks |
| `RRF_K` | 60 | RRF smoothing parameter |
| `VECTOR_DB_PATH` | `./LocalVector` | ChromaDB storage location |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | Local embedding model (1024-dim) |
| `MAX_TOP_K` | 10 | Largest top-K the UI slider allows |
| `RETRIEVER_K` | 20 | Underlying retriever size (covers max candidate pool) |
| `candidate_pool_size()` | max(top_k * 2, 10) | Candidates each retriever fetches before fusion |

---

## Build Status

| Component | Status |
|-----------|--------|
| Streamlit UI | ✅ Ready (app Q&A flow pending exit check) |
| PDF Upload | ✅ Implemented |
| **Vector Search** | ✅ Implemented (local Qwen3 embeddings, CUDA fp16) |
| BM25 Search | ✅ Implemented (verified token-list preprocessing) |
| Hybrid Search | ✅ Implemented |
| RRF Fusion | ✅ Implemented (single shared `retrieval.py`) |
| Answer Generation | ✅ Implemented (configurable top_k, history-safe) |
| Gemini API Failover | ✅ Implemented (for LLM only) |
| Local Embeddings | ✅ Implemented & verified (Qwen3, no quota limits) |
| Side-by-Side | ✅ Implemented |
| Citations | ✅ Implemented (1-based page numbers, `_display_page`) |
| Chat History | ✅ Implemented (KeyError on 2nd question fixed) |
| Multi-PDF Isolation | ✅ Implemented (content-hashed collections) |
| Retrieval Evaluation | ✅ **Complete** (Phase 3, results committed) |
| Answer-Quality Evaluation | ✅ **Complete** (Phase 4, commit `8b7ff4c`) |
| Evaluation Module (`evaluation.py`) | ✅ Rewritten (Phase 4: loads/aggregates `results/answer_quality_*`) |

---

## Environment Requirements

- **Python**: 3.13
- **API Keys**: `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3` (for LLM generation only)
- **Model Download**: First run will download `Qwen/Qwen3-Embedding-0.6B` (~1.2 GB)

## Dependencies

See `pyproject.toml`: langchain, langchain-google-genai, Chroma, streamlit, rank-bm25, sentence-transformers, torch

---

## Development Notes

### Architecture: Local vs API Embeddings

The embedding model was migrated from Gemini to local Qwen3-Embedding-0.6B:

| Aspect | Before (Gemini) | After (Qwen3 Local) |
|--------|-----------------|---------------------|
| Embeddings | API calls | Local model |
| Quota Limits | Yes (free tier) | None |
| Latency | Network dependent | Local GPU/CPU |
| Dimension | 3072 | 1024 |
| Collection Name | `hybrid` | `hybrid_qwen3` |

### Recent Changes (2026-12-12 session — Phase 4 completed & committed `8b7ff4c`)

**Phase 4: answer-quality evaluation (LLM-as-judge)**
- New `eval/run_answer_eval.py`: generates answers per mode (Vector/BM25/Hybrid)
  via the shared retrieval+generation path, then scores each answer with a
  single-call Gemini judge — faithfulness, answer correctness, context
  precision, context recall. The 12 `unanswerable` questions get a decline
  score instead (does the system refuse rather than hallucinate?).
- **RAGAS rejected (explained choice):** it needs an OPENAI_API_KEY by default
  and 10–30 judge calls per row (claim decomposition + verification). On a
  free tier that is thousands of calls for 144 rows. The rubric judge needs
  exactly 1 call per row (144 total), reuses the project's key-failover +
  SQLite-cache + throttle infrastructure, and its metric definitions mirror
  RAGAS.
- Judge infrastructure: separate `answer_cache`/`judge_cache` tables (failed
  judgments are never cached → they retry on the next run), `CACHE_VERSION`-
  keyed keys, per-minute throttle, `--subset N` / `--ids q001,q002` / `--rpm`
  / `--recompute` flags.

**The false-decline bug (root-caused with a controlled experiment):**
- First full run: all 3 modes declined ~24/36 answerable questions
  ("the information is not available in the PDF") even when the evidence was
  chunk #1 in context.
- A 5-variant experiment isolated the cause: questions reference papers by
  author ("according to the Klangbunrueang paper") but the context never
  contained author names — the model could not resolve the reference.
- Fix: `ingest.py` extracts the first author from page 1
  (`_extract_doc_authors`, handles MDPI "Citation: X," and Elsevier bylines)
  and stamps `doc_authors` on every chunk; `format_context` and the judge
  prompts now show `[Source, Page, Authors: …]`.
- Chroma metadata is frozen at embed time, so the collection name gained an
  `m2` schema tag (`hybrid_qwen3_m2_*`) → clean one-time rebuild.
- Effect: answer correctness rose from ~0.33–0.41 to **0.65–0.67 across all
  modes**; semantic correctness for Hybrid went 0.13 → 0.70.

**Also this session:**
- `rag/evaluation.py` rewritten: real aggregation of the judge results
  (`load_raw_results` / `aggregate` / `compare_modes`); the deprecated
  self-similarity/Jaccard metrics are gone; package exports updated.
- `API_set.py`: dead Gemini-embedding code and unused key helpers removed
  (embeddings are local Qwen3 since the earlier migration).
- CLI + Streamlit import chains verified after every change.

**Verification done this session:**
- Full Phase 4 run: 144 rows (48 questions × 3 modes), 0 judge failures,
  results in `results/answer_quality_raw.jsonl` + `answer_quality_summary.csv`
- Trap questions q043 (EfficientNetB0 in the wrong paper) and q048 (the other
  paper's funding statement) were both correctly declined — score 1.0
- Phase 0B exit check (Streamlit app clicked through with slider 3/5/10) is
  still pending

### Known Limitations
- Residual false declines: 8–12/36 answerable questions still decline per
  mode; only 1–2 of those had the evidence in context (e.g. q004: the
  Shatnawi page-1 chunk was not retrieved at K=5 — a retrieval miss, not a
  generation bug)
- No persistence of chat history across sessions
- BM25 preprocessing has no stemming
- Streamlit app Q&A flow not yet exercised end-to-end after the fixes
  (import chain verified only); Phase 0B exit check pending
- `docs/corpus/` PDFs are committed (17 MB) — fine for a portfolio repo
- LLM-judge scores are single-call judgments (no second-opinion pass); judge
  model = `gemini-3.5-flash-lite`

---

## WHERE WE ARE — Handoff for next session

**Last commit:** `8b7ff4c` (Phase 4: answer-quality evaluation, LLM-as-judge).

**Task doc:** `CLAUDE_TASK_evaluation_study.md` — follow phases in order.

**Done:** Phase 0 (orientation) · 0B (bugs found+fixed) · 1 (shared code
path) · 2 (corpus + 48-question dataset) · 3 (retrieval eval + results) ·
**4 (answer-quality eval + results)**.

**Phase 4 verdict (from real runs in `results/answer_quality_summary.csv`):**
All 5 requirements from the task doc are met:
1. ✅ Answers generated per mode via the shared generation code
2. ✅ Scored with an LLM-as-judge via Gemini (RAGAS rejected and explained —
   it needs an OpenAI key + 10–30 judge calls/row on a free tier)
3. ✅ Throttle + key failover + resumable cache + subset-first runs
4. ✅ All 12 unanswerable questions scored — perfect 1.0 decline rate (no
   hallucination, trap questions included)
5. ✅ Deprecated `evaluation.py` replaced with real metrics

And we got what we wanted: **Hybrid leads on answer correctness (0.683),
context precision (0.443) and context recall (0.853)** — backing the Phase 3
retrieval claim with end-to-end answer evidence. The numbers are honest (no
invented values), and the margin over Vector/BM25 is modest but consistent.

**Headline tables** (details in the Evaluation Results section below):
- Retrieval (Phase 3): Hybrid best Hit@K at every K (Hit@5 0.806, Hit@10
  0.917); biggest edge on multi_chunk.
- Answer quality (Phase 4): Hybrid best correctness + context
  precision/recall; faithfulness 1.0; decline rate 1.0 everywhere.

**NEXT → Phase 5 (optional reranker/ablations) or straight to Phase 6:**
1. Phase 5 (optional): add a cross-encoder reranker as a fourth mode
   (Hybrid + Rerank); optionally ablate chunk size (500/1000/1500) and RRF k.
   Add each variant to the SAME results tables.
2. Phase 6: charts into `results/figures/`, README rewrite leading with the
   question + setup + results + 3-4 honest takeaways (including where hybrid
   did NOT help), architecture diagram, demo GIF placeholder, deploy prep
   (Streamlit Community Cloud / HF Spaces; never commit `.env`).
3. Also still open: the Phase 0B exit check (click through the Streamlit
   app: 3 questions at slider 3/5/10).

Ground rules: one commit per phase, wait for user confirmation between
phases, never invent numbers.

**Env notes:** `.venv/Scripts/python.exe`; Qwen model already downloaded
(cache warm); collections now `hybrid_qwen3_m2_*` (doc_authors schema v2 —
they rebuild once automatically if missing). Run:
- Retrieval eval: `.venv/Scripts/python.exe -m eval.run_retrieval_eval`
- Answer eval: `.venv/Scripts/python.exe -m eval.run_answer_eval`
  (flags: `--subset N`, `--ids q001,q002`, `--rpm N`, `--recompute`)

---

## Evaluation Results (Phases 3–4 Complete)

### Answer-Quality Benchmark Results (Phase 4, commit `8b7ff4c`)

48 questions × 3 modes = 144 answers, each scored by a single-call Gemini
judge (`gemini-3.5-flash-lite`) against the retrieved context and the
hand-verified gold answers. Answerable questions (36) get faithfulness /
correctness / context precision / context recall; unanswerable questions
(12) get a decline score (1.0 = correctly refused, 0.0 = hallucinated).

**Overall (mean per mode):**

| Mode | Faithfulness | Answer Correctness | Context Precision | Context Recall | Decline Rate |
|--------|--------------|--------------------|-------------------|----------------|--------------|
| Vector | 1.000 | 0.646 | 0.380 | 0.726 | 1.000 |
| BM25 | 0.994 | 0.657 | 0.347 | 0.744 | 1.000 |
| **Hybrid** | **1.000** | **0.683** | **0.443** | **0.853** | **1.000** |

**Answer correctness by question type:**

| Mode | keyword | multi_chunk | semantic |
|--------|---------|-------------|----------|
| Vector | 0.500 | **0.767** | 0.671 |
| BM25 | **0.733** | 0.646 | 0.592 |
| **Hybrid** | 0.650 | 0.704 | **0.696** |

**Honest takeaways (from `results/answer_quality_*`):**
- Hybrid retrieval gives the best end-to-end answer quality: highest answer
  correctness (0.683), context precision (0.443) and context recall (0.853),
  with perfect faithfulness — backing the Phase 3 retrieval claim with
  answer-level evidence.
- The margin over Vector/BM25 is modest but consistent. BM25 is actually the
  best single mode on keyword questions (0.733 correctness); Vector wins
  multi_chunk (0.767). Hybrid wins semantic and never falls below 0.65 on
  any category.
- The 12 unanswerable questions are declined correctly by every mode
  (decline rate 1.0), including both trap questions (q043: EfficientNetB0 in
  the wrong paper; q048: the other paper's funding statement) — the system
  does not hallucinate when the answer is not in the documents.
- The decisive engineering fix this phase was **document attribution**:
  stamping the first author (`doc_authors`) on every chunk and showing
  `[Source, Page, Authors]` in the prompt fixed a false-decline bug where
  ~24/36 answerable questions were refused because questions reference
  papers by author name that was not present in the context.
- Known residual: 8–12/36 answerable questions still decline per mode; only
  1–2 of those had the evidence actually in context (retrieval misses at
  K=5, e.g. q004) — a retrieval problem, not a generation one.

**Resume bullet (draft, from these real numbers):**
> Built a hybrid RAG system (Chroma dense + BM25 + RRF) and a two-stage
> evaluation (retrieval metrics + LLM-as-judge answer scoring) over a
> hand-verified 48-question benchmark; hybrid retrieval improved Hit@10 from
> 83.3% to 91.7% and end-to-end answer correctness from 64.6% (vector-only)
> to 68.3%, with a 100% correct-refusal rate on unanswerable questions.

### Retrieval Benchmark Results (Phase 3)

36 answerable questions (12 keyword / 12 semantic / 12 multi_chunk) over 2
lung-cancer CNN papers (225 chunks, local Qwen3 embeddings). Hit@K = fraction
of questions with at least one ground-truth (source, page) chunk in top-K.

**Overall (Hit@K / Recall@K / MRR):**

| Mode | K=3 | K=5 | K=10 |
|--------|-----|-----|------|
| Vector | 0.694 / 0.593 / 0.505 | 0.778 / 0.704 / 0.524 | 0.833 / 0.769 / 0.532 |
| BM25 | 0.694 / 0.579 / 0.551 | 0.750 / 0.662 / 0.563 | 0.833 / 0.759 / 0.573 |
| **Hybrid** | **0.722 / 0.620 / 0.519** | **0.806 / 0.713 / 0.538** | **0.917 / 0.875 / 0.553** |

**Hit@5 by question type:**

| Mode | keyword | semantic | multi_chunk |
|--------|---------|----------|-------------|
| Vector | 0.667 | 0.833 | 0.833 |
| BM25 | 0.667 | 0.750 | 0.833 |
| **Hybrid** | **0.667** | **0.833** | **0.917** |

**Honest takeaways (from `results/`):**
- Hybrid retrieval gives the best Hit@K at every K, with its largest edge on
  **multi_chunk questions** (0.917 vs 0.833 Hit@5) — exactly where RRF fusion
  over dense + keyword candidates should help.
- BM25 matches the dense retrievers on keyword questions and has the best
  MRR there (0.521) — exact terms rank highest with a keyword index.
- On this small corpus the dense baseline is strong; the Hybrid gain at K=3
  (+0.028 Hit@3) is modest. Numbers come from `results/retrieval_summary.csv`.
- The 12 `unanswerable` questions are excluded here (no evidence exists to
  retrieve); they are scored in Phase 4 on whether the system declines.

**Resume bullet (draft, from these real numbers):**
> Built a hybrid RAG retrieval system (Chroma dense + BM25 + Reciprocal Rank
> Fusion) and a reproducible evaluation harness; hybrid retrieval improved
> Hit@5 from 77.8% to 80.6% and Hit@10 from 83.3% to 91.7% over a 48-question
> benchmark across 2 documents, with the largest gains on multi-chunk
> questions (83.3% → 91.7% Hit@5).

### What We Have Achieved (Phases 0B-4 Complete)

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 0B | Bug findings documented | ✅ Complete |
| 1 | Shared retrieval code path (`retrieval.retrieve`) | ✅ Complete |
| 2 | Multi-document benchmark corpus | ✅ 2 PDFs in `docs/corpus/` (225 chunks) |
| 2 | Evaluation dataset | ✅ 48 questions in `eval/dataset.jsonl` |
| 3 | Retrieval evaluation harness + results | ✅ `eval/run_retrieval_eval.py`, `results/` |
| 4 | Answer-quality eval harness + results (LLM-as-judge) | ✅ `eval/run_answer_eval.py`, `results/` |

### Corpus Documents

Two lung cancer CNN papers in `docs/corpus/`:
- "AI-Powered Lung Cancer Detection" by Klangbunrueang et al. (145 chunks)
- "Deep learning-based approach to diagnose lung cancer using CT-scan images" by Shatnawi et al. (80 chunks)

### Evaluation Dataset (`eval/dataset.jsonl`)

48 questions across 4 categories:
- **12 keyword** - Exact terms, DOI, author names, model names
- **12 semantic** - Conceptual/paraphrased questions about detection difficulty, techniques
- **12 multi_chunk** - Questions requiring evidence from multiple pages/chunks
- **12 unanswerable** - Information not present in documents (tests "I don't know" handling)

### Run the Evaluation

**Phase 3 — retrieval metrics (no LLM calls):**

```bash
cd D:\Hybrid_RAG
.venv/Scripts/python.exe -m eval.run_retrieval_eval
```

**Phase 4 — answer quality (LLM-as-judge, uses Gemini quota):**

```bash
cd D:\Hybrid_RAG
.venv/Scripts/python.exe -m eval.run_answer_eval
```

**Options (both harnesses):**
- `--subset N` - Evaluate only first N questions (for testing / quota estimation)
- `--recompute` - Ignore cache and re-run all queries

**Phase 4 only:**
- `--ids q001,q002` - Evaluate specific question ids
- `--rpm N` - LLM throttle, calls per minute (default 25)

### Metrics Computed (Phase 3, retrieval)

- **Hit@K** – 1 if at least one ground-truth (source, page) tuple lies in top-K
- **Recall@K** – fraction of unique ground-truth tuples found in top-K
- **MRR** – reciprocal rank of first ground-truth hit

At k = 3, 5, 10 for Vector, BM25, Hybrid modes. Unanswerable questions are
skipped (retrieval metrics are undefined without evidence).

### Metrics Computed (Phase 4, answer quality — LLM-as-judge)

- **Faithfulness** – every claim in the answer is supported by the retrieved context
- **Answer correctness** – the answer conveys the same key facts as the gold answer
- **Context precision** – fraction of retrieved context actually relevant to the question
- **Context recall** – the context contains all information needed for the gold answer
- **Decline score** (unanswerable questions) – 1.0 = correctly refused, 0.0 = hallucinated

One Gemini judge call per (question, mode) row; scored on a 0.0–1.0 scale.

### Output Files

| File | Purpose |
|------|---------|
| `results/retrieval_raw.jsonl` | Per-question raw retrieval metrics |
| `results/retrieval_summary.csv` | Summary with mean Hit@K, Recall@K, MRR |
| `results/answer_quality_raw.jsonl` | Per-question judge scores + generated answers |
| `results/answer_quality_summary.csv` | Summary with mean judge metrics + decline rate |
| `evaluation_cache.db` | SQLite cache for resumable runs (versioned keys; `retrieval_cache` + `answer_cache` + `judge_cache` tables) |

### Fairness Implementation Details

- **One shared code path**: the eval harness, CLI and Streamlit app all go
  through `rag.retrieval.retrieve()` and `rag.ingest.index_pdf()`
- **Candidate pools**: Both retrievers fetch `candidate_pool_size(top_k) = max(top_k * 2, 10)` candidates before fusion
- **Corpus-wide ranking**: per-PDF result lists are fused with RRF across
  PDFs, so no PDF gets a head-of-queue advantage in multi-document queries
- **BM25 preprocessing**: lowercase + punctuation-stripped token list
- **Retriever sizing**: underlying retrievers are built with `k=20`
  (`candidate_pool_size(MAX_TOP_K)`) so top-K up to 10 always returns
  exactly K chunks
- **Document attribution**: `ingest.py` stamps `doc_authors` (first author,
  extracted from page 1) on every chunk; `format_context` shows
  `[Source, Page, Authors]` so the generator can resolve questions that
  reference a paper by author name (collections: `hybrid_qwen3_m2_*`)

### Next Steps (Phases 5-6)

1. **Phase 5 (optional)**: Cross-encoder reranker (Hybrid + Rerank as a
   fourth mode); optional ablations (chunk size 500/1000/1500, RRF k)
2. **Phase 6**: Charts into `results/figures/`, README rewrite leading with
   results, architecture diagram, demo GIF placeholder, deploy prep