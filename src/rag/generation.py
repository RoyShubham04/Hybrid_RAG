"""Answer generation for RAG."""

from typing import List

from .config import TOP_K


def format_context(retrieved_docs: List, top_n: int = TOP_K) -> str:
    """Format retrieved documents as context string with source attribution."""
    formatted_context = "\n\n".join(
        f"Document {i} [Source: {doc.metadata.get('source', 'unknown')}, "
        f"Page {int(doc.metadata.get('page', -1)) + 1 if doc.metadata.get('page') is not None else '?'}"
        f"{', Authors: ' + doc.metadata['doc_authors'] if doc.metadata.get('doc_authors') else ''}]:\n"
        f"{doc.page_content}"
        for i, doc in enumerate(retrieved_docs[:top_n], start=1)
    )
    return formatted_context


def build_prompt(question: str, context: str) -> str:
    """Build RAG prompt."""
    prompt = f"""Answer the question using only the provided context.

If the answer is not available in the context,
say that the information is not available in the PDF.

Context:
{context}

Question:
{question}

Answer:"""
    return prompt


def extract_text_from_response(response) -> str:
    """
    Extract text from Gemini response.

    Handles the case where langchain-google-genai returns
    a list of content blocks instead of a plain string.
    """
    if isinstance(response.content, list):
        # Find the text block from the list
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text", "")
            elif isinstance(block, str):
                return block
        # Fallback: join all text content
        return " ".join(str(block) for block in response.content)
    else:
        return response.content


def generate_answer(question: str, retrieved_docs: List, llm_invoke_fn, top_k: int = TOP_K) -> dict:
    """
    Generate an answer using retrieved documents.

    Args:
        question: User question
        retrieved_docs: List of retrieved Document objects
        llm_invoke_fn: Function to invoke the LLM
        top_k: Maximum number of chunks to use for context

    Returns:
        Dictionary with question, answer, and contexts
    """
    formatted_context = format_context(retrieved_docs, top_n=top_k)
    prompt = build_prompt(question, formatted_context)

    response = llm_invoke_fn(prompt)
    answer = extract_text_from_response(response)

    return {
        "question": question,
        "answer": answer,
        "contexts": [doc.page_content for doc in retrieved_docs[:top_k]]
    }