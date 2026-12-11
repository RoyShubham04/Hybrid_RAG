"""Backend for the Hybrid RAG Streamlit application.

Thin wrapper over the shared pipeline: `ingest.index_pdf` builds the
indexes, `retrieval.retrieve` runs Vector/BM25/Hybrid, and this module
adds only what is Streamlit-specific (answer generation with chat history).

Embeddings run locally (Qwen/Qwen3-Embedding-0.6B), so indexing has no API
quota. Gemini API keys (with failover) are used only for answer generation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make project root importable (for API_set) no matter how Streamlit runs us.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from API_set import invoke_with_fallback

from .ingest import index_pdf as load_document  # noqa: F401  (app-facing name)
from .retrieval import retrieve
from .config import TOP_K


def _display_page(metadata: dict) -> int:
    """Convert stored 0-based page metadata to the 1-based page the UI and
    the prompt show. Single shared convention (Phase 0B bug #4)."""
    try:
        return int(metadata.get("page", -1)) + 1
    except (TypeError, ValueError):
        return 0


def generate_answer(query: str, documents: list, chat_history=None) -> str:
    """Generate an answer grounded only in retrieved document context."""
    if not documents:
        return "I couldn't find relevant information in the selected PDF."

    formatted_context = "\n\n".join(
        f"Document {i} (page {_display_page(doc.metadata)}):\n{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )

    # Assistant messages in the app store `rag_answer`/`hybrid_answer` and
    # no `content`, so read both shapes. Hybrid's answer is the assistant
    # turn for BOTH systems' history: same turns, fair comparison.
    history_text = ""
    if chat_history:
        recent = [item for item in chat_history[-6:] if item.get("role") == "user" or item.get("assistant_answer")]
        lines = []
        for item in recent:
            if item["role"] == "user":
                lines.append(f"User: {item['content']}")
            else:
                lines.append(f"Assistant: {item.get('assistant_answer', '')}")
        history_text = "\n".join(lines)

    prompt = f"""
You are a document question-answering assistant.
Answer the current question using only the provided PDF context.
If the answer is not present in the context, clearly say that the information
is not available in the PDF. Do not invent facts.
Use conversation history only to resolve references in the current question;
the PDF context remains the only source of factual answers.

Recent conversation:
{history_text or "No previous conversation."}

Retrieved PDF context:
{formatted_context}

Current question:
{query}

Answer:
"""
    response = invoke_with_fallback(prompt)
    # Handle list of content blocks (gemini-3.5-flash-lite returns this format)
    if isinstance(response.content, list):
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text", "")
            elif isinstance(block, str):
                return block
        return " ".join(str(block) for block in response.content)
    return response.content
