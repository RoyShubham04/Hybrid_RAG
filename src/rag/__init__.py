"""Hybrid RAG - Document Q&A with citations."""

from .config import *
from .retrieval import hybrid_retrieval, RetrieverManager
from .generation import generate_answer, extract_text_from_response
from .cache import SQLiteCache, create_fingerprint
from .evaluation import (
    load_raw_results,
    load_summary,
    aggregate,
    compare_modes,
)

__version__ = "0.1.0"
__all__ = [
    "hybrid_retrieval",
    "RetrieverManager",
    "generate_answer",
    "extract_text_from_response",
    "SQLiteCache",
    "create_fingerprint",
    "load_raw_results",
    "load_summary",
    "aggregate",
    "compare_modes",
]


def main():
    """CLI entry point - delegates to cli.py"""
    from .cli import main as cli_main
    return cli_main()