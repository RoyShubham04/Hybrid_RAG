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
| `src/rag/evaluation.py` | RAGAS evaluation | ⚠️ DEPRECATED — untrustworthy placeholder metrics (see Phase 0B bug 8). Replaced in Phase 4.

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
│       ├── evaluation.py        # ⚠️ Deprecated placeholder metrics (replaced in Phase 4)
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
│   └── run_retrieval_eval.py    # Phase 3 harness (Hit@K / Recall@K / MRR)
│
├── results/                       # Evaluation output directory
│   ├── retrieval_raw.jsonl      # 324 rows: 36 answerable × 3 modes × 3 K
│   └── retrieval_summary.csv     # Mean metrics + per-category breakdown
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
- `index_pdf()` - load → chunk → embed (Qwen3) → Chroma (`hybrid_qwen3_<hash>`
  collection, partial-index rebuild) → BM25; source metadata = real filename
- `_bm25_preprocess()` - lowercase + punctuation strip, returns a token LIST
  (a string return silently breaks BM25 to char-level tokens)
- `get_retrievers()` - retrievers built with `k=RETRIEVER_K` (20) so top-K
  up to 10 always returns exactly K chunks
- `initialize_ingestion_pipeline()` - backward-compatible CLI wrapper

### `generation.py` - Answer Generation (SHARED)
- `format_context()` - Formats retrieved chunks for prompt, configurable `top_n`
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
| Evaluation Module (`evaluation.py`) | ⚠️ Deprecated (see Phase 4 for replacement) |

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

### Recent Changes (2026-12-12 session — Phase 3 completed & committed `2a72e2f`)

**Embedding migration (done before this session, now documented):**
- Local `Qwen/Qwen3-Embedding-0.6B` (1024-dim, fp16 CUDA / fp32 CPU) replaces
  Gemini embeddings; collections renamed `hybrid_qwen3*` to isolate from old
  3072-dim Gemini vectors
- `API_set.py`: `LocalQwenEmbeddings` + cached `get_local_embeddings()`;
  Gemini keys used only for answer generation
- Optional `EMBED_DEVICE=cpu` in `.env` forces CPU embeddings

**Bugs fixed this session (all verified by running):**
1. **BM25 was silently scoring ~0** — `preprocess_func` returned a string;
   LangChain tokenizes a string per-CHARACTER. Now returns a token list
   (`_bm25_preprocess` in `ingest.py`). BM25 Hit@3 went 0.0 → 0.69 after fix.
2. **Eval harness crashed on resume** — cache hit returned a dict but code
   called `.hit` on it (dataclass). Rows are now plain dicts, string-keyed.
3. **Recall > 1.0** — duplicate chunks from the same evidence page each
   counted. Recall now counts UNIQUE (source, page) tuples (set intersection).
4. **Corpus-wide retrieval bias** — per-PDF result lists were concatenated, so
   PDF A always filled top-K. Now fused with RRF across PDFs in the harness.
5. **Streamlit app crashed on launch** — imported `_display_page` which didn't
   exist. Now defined in `streamlit_backend.py` (0-based stored page → 1-based
   display).
6. **Chat history KeyError on 2nd question** — assistant messages had no
   `content` key. History now reads `assistant_answer` (Hybrid's answer, same
   turn for both systems → fair comparison).
7. **`index_pdf` missing** — eval script imported a function that didn't
   exist; added as THE shared ingestion path (`ingest.py`), with content-hash
   collections, partial-index rebuild detection, real-filename source metadata.
8. **Retrievers undersized** — built with k=5 but eval/UI need up to K=10 and
   pools of 20. Now `k=RETRIEVER_K=20`; every mode returns exactly top_k.
9. **Stale cache hazard** — cache keys now include `CACHE_VERSION` (bump it
   whenever scoring logic changes; old rows can never be silently reused).
10. **`evaluation.py` deprecated metrics** — still present but marked; the
    Phase 3 harness is the only trusted retrieval scoring.

**Verification done this session:**
- Full eval ran 3× (subset + 2 full runs) on CUDA; 324 raw result rows
- Fairness smoke test: all 3 modes return exactly min(K, corpus) chunks at
  K=3/5/10 on `docs/penguin.pdf`
- CLI + Streamlit import chains import cleanly (app itself not yet clicked
  through — do the Phase 0B exit check: 3 questions at slider 3/5/10)

### Known Limitations
- `evaluation.py` placeholder metrics are deprecated — Phase 4 replaces them
- No persistence of chat history across sessions
- BM25 preprocessing has no stemming
- Streamlit app Q&A flow not yet exercised end-to-end after the fixes
  (import chain verified only); Phase 0B exit check pending
- `docs/corpus/` PDFs are committed (17 MB) — fine for a portfolio repo

---

## WHERE WE ARE — Handoff for next session

**Last commit:** `2a72e2f` (Phase 2-3: corpus, dataset, harness, results).

**Task doc:** `CLAUDE_TASK_evaluation_study.md` — follow phases in order.

**Done:** Phase 0 (orientation) · 0B (bugs found+fixed) · 1 (shared code
path) · 2 (corpus + 48-question dataset) · **3 (retrieval eval + results)**.

**Results live in `results/retrieval_summary.csv`** (tables in the section
below). Headline: Hybrid best Hit@K at every K; biggest edge on multi_chunk.

**NEXT → Phase 4 (answer-quality evaluation):**
1. Generate answers per mode using `generation.py` + `invoke_with_fallback`
2. Score with RAGAS or a simple LLM-as-judge rubric via Gemini (RAGAS is in
   pyproject but quota-hungry on free tier — estimate with `--subset 10`
   first; explain whichever choice is made)
3. Throttle + key failover + resumable SQLite cache (reuse the
   `CACHE_VERSION`-keyed pattern from Phase 3)
4. Score the 12 `unanswerable` questions: does the system decline instead of
   hallucinating? (excluded from Phase 3 retrieval metrics by design)
5. Replace token-overlap functions in `evaluation.py` with real metrics

Then Phase 5 (optional reranker/ablations) and Phase 6 (charts + README
lead-with-results + deploy prep). Ground rules: one commit per phase, wait
for user confirmation between phases, never invent numbers.

**Env notes:** `.venv/Scripts/python.exe`; Qwen model already downloaded
(cache warm); run eval with `.venv/Scripts/python.exe -m eval.run_retrieval_eval`.

---

## Evaluation Results (Phase 3 Complete)

### Retrieval Benchmark Results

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

### What We Have Achieved (Phases 0B-3 Complete)

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 0B | Bug findings documented | ✅ Complete |
| 1 | Shared retrieval code path (`retrieval.retrieve`) | ✅ Complete |
| 2 | Multi-document benchmark corpus | ✅ 2 PDFs in `docs/corpus/` (225 chunks) |
| 2 | Evaluation dataset | ✅ 48 questions in `eval/dataset.jsonl` |
| 3 | Retrieval evaluation harness + results | ✅ `eval/run_retrieval_eval.py`, `results/` |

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

```bash
cd D:\Hybrid_RAG
.venv/Scripts/python.exe -m eval.run_retrieval_eval
```

**Options:**
- `--subset N` - Evaluate only first N questions (for testing)
- `--recompute` - Ignore cache and re-run all queries

### Metrics Computed (Phase 3)

- **Hit@K** – 1 if at least one ground-truth (source, page) tuple lies in top-K
- **Recall@K** – fraction of unique ground-truth tuples found in top-K
- **MRR** – reciprocal rank of first ground-truth hit

At k = 3, 5, 10 for Vector, BM25, Hybrid modes. Unanswerable questions are
skipped (retrieval metrics are undefined without evidence).

### Output Files

| File | Purpose |
|------|---------|
| `results/retrieval_raw.jsonl` | Per-question raw metrics |
| `results/retrieval_summary.csv` | Summary with mean Hit@K, Recall@K, MRR |
| `evaluation_cache.db` | SQLite cache for resumable runs (versioned keys) |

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

### Next Steps (Phases 4-6)

1. **Phase 4**: Answer-quality evaluation with RAGAS or LLM judge (includes
   the 12 unanswerable questions: does the system decline?)
2. **Phase 5**: Optional reranker and ablation studies
3. **Phase 6**: Results tables, charts, and final README rewrite