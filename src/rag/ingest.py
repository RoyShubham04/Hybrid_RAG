"""Document ingestion for Hybrid RAG.

Single shared ingestion path used by the Streamlit app, the CLI and the
evaluation harness: PyPDFLoader -> RecursiveCharacterTextSplitter ->
local Qwen3 embeddings -> Chroma (content-hashed collection) + BM25.
"""

import gc
import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    PDF_PATH,
    VECTOR_DB_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVER_K,
    TOP_K,
)
from API_set import get_local_embeddings

# Chroma storage directory (a Path)
CHROMA_DIR = Path(VECTOR_DB_PATH)

# Embed and store chunks in small groups to keep memory flat.
INDEX_BATCH_SIZE = 32


def _hash_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB pieces (never holds the whole PDF in RAM)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_collection_name(file_hash: str) -> str:
    """Content-hashed collection name.

    The "qwen3" tag keeps these collections separate from any old Gemini
    ones (different embedding size: 1024 vs 3072). Hashing per file means
    two different PDFs can never poison each other's index.

    The "m2" tag is the metadata-schema version: v2 stamps `doc_authors`
    on every chunk (Phase 4). Chroma stores metadata at embed time, so a
    schema change needs a one-time rebuild under a new name.
    """
    return "hybrid_qwen3_m2_" + file_hash[:20]


def _extract_doc_authors(first_page_text: str) -> str | None:
    """Best-effort first-author extraction from a paper's first page.

    Phase 4: questions reference papers by author name ("according to the
    Klangbunrueang paper"), but chunk text rarely contains the authors.
    The header is stamped on every chunk so the generator can resolve such
    references. Handles two common layouts; returns None if neither
    matches (context then falls back to the filename only).
    """
    text = " ".join(first_page_text.split())

    # MDPI style: "Citation: Klangbunrueang, R.; Pookduang, P.; ..."
    match = re.search(r"Citation:\s*([A-Z][a-zA-Z]+),", text)
    if match:
        return match.group(1) + " et al."

    # Elsevier style: "... images Mohammad Q. Shatnawi * , Qusai Abuein , ..."
    match = re.search(r"([A-Z][a-z]+(?: [A-Z]\.)* [A-Z][a-z]+)\s*\*?\s*,", text)
    if match:
        return match.group(1)

    return None


def _bm25_preprocess(text: str) -> list[str]:
    """Tokenize for BM25: lowercase + strip punctuation.

    BM25Retriever.preprocess_func must return a token LIST (it is applied to
    both documents and queries); returning a string would iterate characters.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def load_pdf(pdf_path: Path = PDF_PATH):
    """Load PDF and return pages."""
    docs = PyPDFLoader(str(pdf_path)).load()
    print(f"Loaded {len(docs)} PDF pages.")
    return docs


def split_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks


def _open_store(collection_name: str, embedding_model) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embedding_model,
    )


def create_vector_store(chunks, embedding_model, collection_name: str) -> Chroma:
    """Create or reuse the Chroma collection for this content hash.

    A stored count that doesn't match the expected chunk count means an
    earlier run was interrupted: rebuild instead of silently retrieving
    from a partial index.
    """
    vectorstore = _open_store(collection_name, embedding_model)
    existing = vectorstore._collection.count()

    if existing and existing != len(chunks):
        print("Existing database does not match this PDF. Rebuilding...")
        vectorstore.delete_collection()
        vectorstore = _open_store(collection_name, embedding_model)
        existing = 0

    if existing == 0:
        print("Creating new vector database...")
        for start in range(0, len(chunks), INDEX_BATCH_SIZE):
            vectorstore.add_documents(chunks[start:start + INDEX_BATCH_SIZE])
        print("Embeddings successfully stored!")
    else:
        print("Existing vector database found; skipping embedding.")

    print(f"Total stored chunks: {vectorstore._collection.count()}")
    return vectorstore


def get_retrievers(chunks, vectorstore, top_k: int = TOP_K):
    """Create vector and BM25 retrievers sized for the largest top-K any
    caller may request (see config.RETRIEVER_K)."""

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        k=top_k,
        preprocess_func=_bm25_preprocess,
    )
    print(f"Retrievers created (k={top_k}).")
    return vector_retriever, bm25_retriever


def index_pdf(pdf_path: Path, original_filename: str | None = None) -> dict:
    """Load, split, and index one PDF. The single shared ingestion path.

    Reuses the content-hashed Chroma collection when this exact PDF was
    already indexed. BM25 is always rebuilt in-memory from the same chunks
    that are (or were) embedded, so the two indexes can never diverge.

    Returns a resource dict consumed by retrieval.retrieve().
    """
    pdf_path = Path(pdf_path)
    file_hash = _hash_file(pdf_path)
    collection_name = _safe_collection_name(file_hash)

    docs = PyPDFLoader(str(pdf_path)).load()
    if not docs:
        raise ValueError("No readable pages were found in this PDF.")
    page_count = len(docs)

    doc_authors = _extract_doc_authors(docs[0].page_content) if docs else None

    chunks = split_documents(docs)
    del docs  # chunks hold everything we need; free the full page text
    if not chunks:
        raise ValueError("No text chunks could be extracted from this PDF.")

    # Chunk source metadata must be the real filename, not a temp path,
    # so citations and multi-document retrieval work.
    filename = original_filename or pdf_path.name
    for chunk in chunks:
        chunk.metadata["source"] = filename
        if doc_authors:
            chunk.metadata["doc_authors"] = doc_authors

    embedding_model = get_local_embeddings()
    vectorstore = create_vector_store(chunks, embedding_model, collection_name)

    # Retriever k must cover the largest candidate pool (top_k * 2), not
    # just top_k, or top_k > 5 quietly returns fewer chunks (Phase 0B #2).
    vector_retriever, bm25_retriever = get_retrievers(
        chunks, vectorstore, top_k=RETRIEVER_K
    )

    result = {
        "filename": filename,
        "file_hash": file_hash,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "vector_count": vectorstore._collection.count(),
        "vector_retriever": vector_retriever,
        "bm25_retriever": bm25_retriever,
        "vectorstore": vectorstore,
    }
    gc.collect()
    return result


def initialize_ingestion_pipeline(pdf_path: Path = PDF_PATH):
    """Backward-compatible wrapper returning (vector, bm25, chunks)."""
    resources = index_pdf(pdf_path)
    return resources["vector_retriever"], resources["bm25_retriever"], None
