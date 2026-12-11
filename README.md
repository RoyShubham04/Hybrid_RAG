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
├── .env                    # Gemini API keys (GEMINI_API_KEY_1/2/3)
├── API_set.py              # API key management & failover logic
├── pyproject.toml          # Python dependencies
├── requirements.txt        # Legacy requirements list
├── README.md               # This file
│
├── src/
│   └── rag/
│       ├── __init__.py          # Package initialization
│       ├── config.py            # Configuration constants
│       ├── ingest.py            # PDF ingestion pipeline
│       ├── retrieval.py         # RRF algorithm & RetrieverManager
│       ├── generation.py        # Prompt building & answer extraction
│       ├── cache.py             # SQLite caching utilities
│       ├── evaluation.py        # RAGAS evaluation functions
│       ├── cli.py               # Command-line interface
│       ├── streamlit_app.py     # Streamlit UI
│       └── streamlit_backend.py # Streamlit backend logic
│
├── docs/
│   ├── penguin.pdf              # Sample PDF for testing
│   └── corpus/                    # Benchmark corpus (Phase 2 PDFs)
│       ├── AI-Powered_Lung_Cancer_Detection.pdf
│       └── Deep_learning_based_lung_cancer_diagnosis.pdf
│
├── eval/                         # Evaluation scripts and dataset
│   ├── dataset.jsonl            # 48 hand-verified questions
│   ├── source_extracts/           # Plain text page extracts
│   └── run_retrieval_eval.py    # Phase 3 evaluation harness
│
├── results/                       # Evaluation output directory
│   ├── retrieval_raw.jsonl      # Raw metrics output
│   └── retrieval_summary.csv     # Summary statistics
│
├── evaluation_cache.db           # SQLite cache for resumable evaluation runs
│
├── LocalVector/                 # ChromaDB vector storage (runtime)
└── .venv/                      # Virtual environment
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

### `streamlit_backend.py` - Backend Logic
- `load_document()` - PDF loading, chunking, Chroma + BM25 indexing with content-hashed collection names (qwen3 prefix)
- `retrieve()` - Supports Vector/BM25/Hybrid modes with fair candidate pool sampling using local embeddings
- `generate_answer()` - Prompt building with Gemini LLM, 1-based page numbers
- Uses `reciprocal_rank_fusion()` from `retrieval.py` (shared implementation)

### `retrieval.py` - Core Retrieval Logic (SHARED)
- `reciprocal_rank_fusion()` - RRF algorithm implementation
- `RetrieverManager` - Mode-based retrieval (Vector, BM25, Hybrid)
- `hybrid_retrieval()` - Combines vector and BM25 with RRF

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
| Streamlit UI | ✅ Ready |
| PDF Upload | ✅ Implemented |
| **Vector Search** | ✅ Implemented (local Qwen3 embeddings) |
| BM25 Search | ✅ Implemented (case-insensitive, punctuation-aware) |
| Hybrid Search | ✅ Implemented |
| RRF Fusion | ✅ Implemented (shared with `retrieval.py`) |
| Answer Generation | ✅ Implemented (configurable top_k) |
| Gemini API Failover | ✅ Implemented (for LLM only) |
| Local Embeddings | ✅ Implemented (Qwen3, no quota limits) |
| Side-by-Side | ✅ Implemented |
| Citations | ✅ Implemented (1-based page numbers) |
| Chat History | ✅ Implemented |
| Multi-PDF Isolation | ✅ Implemented (content-hashed collections) |
| Evaluation Module | ⚠️ Deprecated (see Phase 4 for replacement) |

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

### Recent Changes
- Migrated embeddings to local Qwen3-Embedding-0.6B (no quota limits)
- Collection name changed to `hybrid_qwen3` to separate from old embeddings
- `API_set.py` now contains `LocalQwenEmbeddings` class with lazy-loaded sentence-transformers
- `ingest.py` and `streamlit_backend.py` updated to use local embeddings
- Fair candidate pool sampling already implemented via `candidate_pool_size(top_k)`

### Known Limitations
- Evaluation metrics in `evaluation.py` are deprecated placeholder functions
- No persistence of chat history across sessions
- BM25 preprocessing is lightweight (lowercase + punctuation strip only; no stemming)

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