"""Hybrid RAG retrieval with RRF fusion.

This module is the SINGLE shared retrieval path. The Streamlit backend,
the CLI, and the evaluation harness all retrieve through ``retrieve()``
so that what is evaluated is exactly what the app runs.
"""

from typing import Any, List

from .config import RRF_K, TOP_K, candidate_pool_size


def reciprocal_rank_fusion(
    retriever_results: List[list],
    k: float = RRF_K,
    top_n: int = TOP_K
) -> list:
    """
    Combine multiple retriever results using Reciprocal Rank Fusion.

    Args:
        retriever_results: List of results from different retrievers
        k: RRF smoothing parameter (higher = less aggressive fusion)
        top_n: Number of top results to return

    Returns:
        List of documents ranked by fused score
    """
    scores = {}
    documents = {}

    for results in retriever_results:
        for rank, doc in enumerate(results, start=1):
            doc_id = (
                doc.page_content,
                tuple(
                    sorted(
                        (key, repr(value))
                        for key, value in doc.metadata.items()
                    )
                )
            )

            documents[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)

    return [documents[doc_id] for doc_id in ranked_ids[:top_n]]


def retrieve(
    query: str,
    vector_retriever,
    bm25_retriever,
    top_k: int = TOP_K,
    mode: str = "Hybrid",
    rrf_k: float = RRF_K,
):
    """Retrieve documents using Vector, BM25, or Hybrid RRF.

    Shared by the Streamlit app, the CLI and the evaluation harness.

    Fairness guarantees (identical for every mode):
    - Both retrievers fetch ``candidate_pool_size(top_k)`` candidates.
    - Every mode returns exactly ``top_k`` chunks (or fewer only when the
      corpus itself is smaller).

    Args:
        query: Search query
        vector_retriever: Vector (dense) retriever
        bm25_retriever: BM25 (keyword) retriever
        top_k: Number of chunks to return
        mode: "Vector", "BM25" or "Hybrid"
        rrf_k: RRF smoothing parameter for Hybrid mode

    Returns:
        List of retrieved documents
    """
    if not query.strip():
        return []

    pool = candidate_pool_size(top_k)

    if mode == "Vector":
        return vector_retriever.invoke(query)[:pool][:top_k]
    if mode == "BM25":
        return bm25_retriever.invoke(query)[:pool][:top_k]

    # Hybrid: fuse equal-sized candidate pools, then cut to top_k
    vector_results = vector_retriever.invoke(query)[:pool]
    bm25_results = bm25_retriever.invoke(query)[:pool]
    return reciprocal_rank_fusion(
        [vector_results, bm25_results],
        k=rrf_k,
        top_n=top_k,
    )


def hybrid_retrieval(query: str, vector_retriever, bm25_retriever, top_n: int = TOP_K, k: float = RRF_K):
    """Backward-compatible alias for ``retrieve(..., mode="Hybrid")``."""
    return retrieve(
        query,
        vector_retriever,
        bm25_retriever,
        top_k=top_n,
        mode="Hybrid",
        rrf_k=k,
    )


class RetrieverManager:
    """Thin convenience wrapper around the shared ``retrieve()`` function."""

    def __init__(self, vector_retriever, bm25_retriever, rrf_k: float = RRF_K):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def vector_only(self, query: str, top_k: int = TOP_K):
        """Retrieve using vector search only."""
        return retrieve(query, self.vector_retriever, self.bm25_retriever,
                        top_k=top_k, mode="Vector")

    def bm25_only(self, query: str, top_k: int = TOP_K):
        """Retrieve using BM25 keyword search only."""
        return retrieve(query, self.vector_retriever, self.bm25_retriever,
                        top_k=top_k, mode="BM25")

    def hybrid(self, query: str, top_k: int = TOP_K):
        """Retrieve using hybrid (vector + BM25 + RRF)."""
        return retrieve(query, self.vector_retriever, self.bm25_retriever,
                        top_k=top_k, mode="Hybrid", rrf_k=self.rrf_k)
