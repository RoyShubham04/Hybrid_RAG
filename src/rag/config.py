"""Configuration for Hybrid RAG system."""

from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Paths
PDF_PATH = BASE_DIR / "docs" / "penguin.pdf"
VECTOR_DB_PATH = BASE_DIR / "LocalVector"
DATASET_PATH = BASE_DIR / "evaluation_dataset.jsonl"
RAW_RESULTS_PATH = BASE_DIR / "rag_raw_results.jsonl"
OUTPUT_CSV_PATH = BASE_DIR / "ragas_evaluation_results.csv"

# Cache paths
EVALUATION_CACHE_PATH = BASE_DIR / "evaluation_cache.db"
GENERATION_CACHE_PATH = BASE_DIR / "generation_cache.db"
QA_CACHE_PATH = BASE_DIR / "qa_cache.db"

# RAG configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 5
RRF_K = 60  # Reciprocal Rank Fusion parameter

# Chromadb storage
CHROMA_DIR = VECTOR_DB_PATH

# Models
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def candidate_pool_size(top_k: int) -> int:
    """Candidates each retriever fetches before fusion/cutting to top_k.

    A larger pool keeps the Hybrid comparison fair for any top_k: both
    retrievers contribute the same number of candidates, then the fused
    list is cut to top_k.
    """
    return max(top_k * 2, 10)


# Retriever sizing: the underlying retrievers must be able to supply the
# largest candidate pool any caller can ask for (the Streamlit slider goes
# up to MAX_TOP_K), otherwise top_k > 5 silently returns fewer chunks.
MAX_TOP_K = 10
RETRIEVER_K = candidate_pool_size(MAX_TOP_K)


# Benchmark corpus directory (Phase 2 PDFs live here)
CORPUS_DIR = BASE_DIR / "docs" / "corpus"

# Version tracking
EVALUATION_VERSION = "rag_eval_v1"