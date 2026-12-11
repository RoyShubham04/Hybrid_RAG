# Task: Turn Hybrid_RAG into a measured retrieval study (portfolio project)

## Goal
This repo is a Hybrid RAG system (Chroma vector search + BM25 + Reciprocal Rank Fusion, Gemini for embeddings and answers, Streamlit UI). It works, but the comparison between Vector RAG and Hybrid RAG is not backed by evidence yet. The goal is to turn it into an **evidence-backed experiment** that can be summarized on a resume with real numbers, for example "Hybrid retrieval improved context recall from X% to Y% on a 40-question benchmark over 5 documents."

The deliverables are:
1. A multi-document benchmark corpus and a hand-verified evaluation dataset.
2. A reproducible evaluation harness that compares Vector, BM25 and Hybrid retrieval (and optionally Hybrid + reranker).
3. Results tables and charts, broken down by question type.
4. A README that leads with the results, plus a deployable demo.

## Existing project facts (do not rediscover, but verify before relying on them)
- Code lives in `src/rag/`: `config.py`, `ingest.py`, `retrieval.py`, `generation.py`, `cache.py`, `evaluation.py`, `cli.py`, `streamlit_app.py`, `streamlit_backend.py`.
- `API_set.py` (repo root) holds 3 free-tier Gemini API keys from `.env` and failover helpers (`invoke_with_fallback`, `create_embeddings_with_failover`).
- Chunking: RecursiveCharacterTextSplitter, 1000 chars, 100 overlap. RRF k=60. Top-K default 5.
- There are existing evaluation-related files (`evaluate_rag.py`, evaluation dataset csv/jsonl, `cache_manager.py`, SQLite caches, `rag_raw_results.jsonl`). Read them first and reuse what is useful instead of duplicating.
- Retrieval and RRF logic currently exist in both `retrieval.py` and `streamlit_backend.py`.

## Ground rules
- **Free-tier API limits are the main constraint.** Cache every embedding, retrieval result and LLM call (reuse the SQLite cache). Make every long-running script resumable and rate-limit aware. Never re-run completed work.
- Do not break the Streamlit app or the CLI. Run them (or a smoke test) after each phase.
- Work phase by phase. At the end of each phase: summarize what changed, show how to run it, and wait for my confirmation before starting the next phase.
- Make one git commit per phase with a clear message.
- Ask before adding any new dependency, and keep dependencies pinned in `pyproject.toml`.
- Keep the code simple and readable; this is a portfolio piece that others will read.
- Do not invent results. All numbers in the README must come from actual runs saved in `results/`.

## Phase 0: Orientation (no code changes)
- Read the README and all files listed above.
- Write a short summary of the current architecture and list anything that blocks a clean evaluation (for example duplicated logic, hard-coded paths, single-PDF assumptions).
- Propose the plan for Phases 0B and 1-6 adapted to what you found. Wait for my approval.

## Phase 0B: Find known bugs, then fix them after my approval (required before any evaluation)
These were found by reading the code, not by running it, so they may be wrong. **Do not fix anything yet.** Work in two steps:
1. **Find:** read the code and go through the bugs listed below one by one. For each one, check whether it is really there (by reading the code or reproducing it) and report: confirmed / not confirmed / partly, with the file, the line or function, and a short explanation. If you disagree with a finding, say why. Also list any additional bugs you notice that are not on this list.
2. **Ask:** present the list of confirmed bugs to me and ask whether I want you to fix them, all or only some. Only after I answer, fix the approved ones, and for each fix add a small test or a clear manual check.

### Must fix (they would make evaluation results wrong or misleading)
1. **Chat history crash on the second question** (`streamlit_backend.py`, `generate_answer`): the history text is built with `item['content']`, but assistant messages stored by `streamlit_app.py` have `rag_answer` / `hybrid_answer` and no `content`, so the second question raises `KeyError`. Fix it so history works with both message shapes. Decide deliberately which answer (Vector or Hybrid) should count as the assistant turn in the history, and keep it identical for both systems so the comparison stays fair.
2. **Unfair Vector vs Hybrid comparison when top-K > 5**: both retrievers are created with a fixed `k=5`, and Vector does `[:top_k]`, so Vector can never return more than 5 chunks while Hybrid can return up to 10 after fusion. Make the retrievers fetch at least `max(top_k, needed)` candidates and make both modes return exactly `top_k` chunks. For Hybrid, fetch a larger candidate pool from each retriever (for example `max(top_k * 2, 10)`), fuse, then cut to `top_k`.
3. **Stale vector index in `ingest.py` and the notebook flow**: Chroma uses the default collection, and if it already contains any data, embedding is skipped even for a different PDF. BM25 is then built from the new PDF while the vector store holds the old one. Use content-hash-based collection names (as `streamlit_backend.py` already does) in every code path, and make sure the vector index and BM25 index always come from the same chunks.
4. **Page number inconsistency**: the UI shows `page + 1` while the LLM prompt gets the raw 0-based `page` metadata, so an answer that mentions a page disagrees with the UI. Pick one convention (1-based), store it consistently, and use it in the prompt, the UI and the evaluation ground truth.
5. **Partial index after a crash or quota error**: if embedding fails midway, the collection exists with some chunks, and the next load sees `count() > 0` and skips embedding, giving silently incomplete retrieval. Compare the stored count to the expected chunk count (or write a completion marker after a successful add), and re-index or resume when they differ. Add chunks in batches so progress survives quota errors.
6. **BM25 tokenization**: `BM25Retriever.from_documents` uses the default whitespace tokenizer with no lowercasing or punctuation stripping, so "Penguin?" does not match "penguin". This weakens the keyword side of the comparison and would make the benchmark unfair to BM25. Pass a `preprocess_func` that lowercases and strips punctuation (a simple regex tokenizer is enough; optional light stemming only if it is easy and tested).
7. **Source metadata for uploaded files**: uploaded PDFs are saved to a temp file, so chunk `metadata["source"]` becomes a temp path. Overwrite it with the original filename so multi-document indexing and citations work.
8. **Evaluation scoring is not trustworthy** (`evaluation.py`): without ground truth it compares the hybrid answer to itself (always 1.0) and picks the winner by answer length; with ground truth it uses word-overlap Jaccard, which rewards long answers. Do not use these numbers for any claim. Mark the functions as deprecated for now; they are replaced in Phase 4.

### Cleanup (do together with Phase 1)
9. Remove the hard-coded `5` in `generation.py` (`format_context` and `contexts[:5]`) so top-K flows through from config.
10. Remove duplicated retrieval/RRF/config code between `retrieval.py` and `streamlit_backend.py` (handled by Phase 1), and remove unused imports (`cli.py`) and the unused `get_api_key` in `API_set.py` if confirmed unused.
11. Update the README so it matches reality (it mentions RAGAS and deleted evaluation files that do not match the current state). Final README rewrite happens in Phase 6, but stop it from making false claims now.

### Phase 0B exit check
- Ask three questions in a row in the Streamlit app (to prove the history crash is gone), with the slider at 3, 5 and 10, and confirm both systems return exactly the requested number of chunks.
- Process two different PDFs back to back and confirm retrieval matches the current PDF.
- Show me a short before/after list of what changed per bug.

## Phase 1: One shared code path
- Make the evaluation harness, CLI and Streamlit UI all use the same retrieval functions (Vector, BM25, Hybrid), so what is evaluated is exactly what the app runs.
- Support multiple documents in one index, with metadata (`source`, `page`) on every chunk.
- Keep top-K and RRF k configurable from `config.py`.

## Phase 2: Corpus and evaluation dataset
- I will place 4-6 PDFs in `docs/corpus/` (mix of technical, narrative and keyword-heavy documents).
- Draft about 40-50 questions from these documents and save them to `eval/dataset.jsonl` with fields: `id`, `question`, `ground_truth_answer`, `evidence_source`, `evidence_page`, `category`.
- Categories (roughly balanced):
  - `keyword`: exact terms, names, codes, numbers (BM25 should do well)
  - `semantic`: paraphrased or conceptual questions (vectors should do well)
  - `multi_chunk`: answer needs information from 2+ chunks or pages
  - `unanswerable`: not in the documents (the system should say so)
- Mark every item as `needs_review: true`. I will verify each question and answer by hand before the dataset is considered final.

## Phase 3: Retrieval evaluation (cheap, no LLM judge)
- For each question and each mode (Vector, BM25, Hybrid), record retrieved chunks and compute: Hit@K, Recall@K (based on evidence source and page), MRR.
- Evaluate at K = 3, 5, 10.
- Save raw results to `results/retrieval_raw.jsonl` and a summary to `results/retrieval_summary.csv`, with an overall row and a per-category breakdown.
- Resumable and cached.

## Phase 4: Answer-quality evaluation
- Generate answers per mode using the existing generation code.
- Score with RAGAS (faithfulness, answer correctness, context precision/recall) using Gemini as the judge, or a simple LLM-as-judge rubric if RAGAS is too quota-hungry on the free tier. Explain the choice.
- Throttle requests, use the key failover, and allow running on a subset first (e.g. 10 questions) to estimate quota use before the full run.
- Replace the token-overlap similarity in `evaluation.py` with these real metrics (keep the old function only if still used).

## Phase 5: Reranker and ablations (optional, after Phases 1-4 are solid)
- Add a cross-encoder reranker (a small local model) as a fourth mode: Hybrid + Rerank.
- Optionally ablate chunk size (500 / 1000 / 1500) and RRF k.
- Add each variant to the same results tables so comparisons stay apples-to-apples.

## Phase 6: Results and presentation
- Generate charts (bar chart per metric, per-category comparison) into `results/figures/`.
- Rewrite the README to lead with: the question being tested, the setup, the results table, 3-4 honest takeaways (including where hybrid did NOT help), and then architecture and usage.
- Add an architecture diagram and a short Streamlit demo GIF placeholder.
- Prepare for deployment (Streamlit Community Cloud or Hugging Face Spaces): handle secrets safely, never commit `.env`.

## Definition of done
- `python -m ...` (or a documented script) reproduces all tables and charts from the cached results.
- README contains real numbers from `results/`.
- The Streamlit app still works and uses the same retrieval code as the evaluation.
- A one-line resume bullet can be written directly from the results.
