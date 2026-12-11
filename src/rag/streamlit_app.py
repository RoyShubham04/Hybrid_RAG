from pathlib import Path
import tempfile
import sys

# Add project root (for API_set) and src (for the rag package) to the path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import streamlit as st

# Import through the rag package so the app shares the same code path
# as the CLI and the evaluation harness
from rag.streamlit_backend import load_document, retrieve, generate_answer, _display_page

st.set_page_config(
    page_title="HybridRAG | Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal custom styling
st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1700px;}
    .hero {padding: 1.1rem 1.4rem; border: 1px solid rgba(128,128,128,.25);
           border-radius: 15px; margin-bottom: 1rem;}
    .muted {opacity: .7; font-size: .9rem;}
    .answer-panel {padding: 1rem; border: 1px solid rgba(128,128,128,.25);
                   border-radius: 12px; min-height: 150px;}
    .source-card {padding: .65rem .8rem; border: 1px solid rgba(128,128,128,.22);
                  border-radius: 9px; margin: .4rem 0;}
    [data-testid="stChatMessage"] {border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


def init_state():
    defaults = {
        "resources": None,
        "messages": [],
        "active_file_hash": None,
        "upload_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# Use shared helper from backend for consistency
page_number = _display_page


def make_source_items(docs):
    return [
        {
            "id": i,
            "page": page_number(doc.metadata),
            "content": doc.page_content,
        }
        for i, doc in enumerate(docs, start=1)
    ]


def render_sources(sources):
    if not sources:
        st.caption("No relevant source chunks were retrieved.")
        return

    for source in sources:
        with st.expander(f"[{source['id']}] PDF page {source['page']}", expanded=False):
            st.write(source["content"])


def render_comparison(message):
    rag_col, hybrid_col = st.columns(2, gap="large")

    with rag_col:
        st.markdown("### Vector RAG")
        st.markdown('<div class="muted">Semantic vector retrieval</div>', unsafe_allow_html=True)
        st.markdown(message.get("rag_answer", "No answer generated."))
        with st.expander("Vector RAG sources", expanded=True):
            render_sources(message.get("rag_sources", []))

    with hybrid_col:
        st.markdown("### Hybrid RAG")
        st.markdown('<div class="muted">Vector + BM25 + Reciprocal Rank Fusion</div>', unsafe_allow_html=True)
        st.markdown(message.get("hybrid_answer", "No answer generated."))
        with st.expander("Hybrid RAG sources", expanded=True):
            render_sources(message.get("hybrid_sources", []))


init_state()

with st.sidebar:
    st.title("🧠 RAG Comparison")
    st.caption("Compare Vector RAG and Hybrid RAG")
    st.divider()

    st.subheader("1. Upload a PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        help="The PDF is indexed locally using ChromaDB and BM25.",
    )

    if uploaded_file is not None:
        if st.button("Process document", type="primary", use_container_width=True):
            temp_path = None
            try:
                with st.spinner("Extracting, chunking and indexing your PDF..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        temp_path = Path(tmp.name)

                    resources = load_document(
                        temp_path,
                        original_filename=uploaded_file.name,
                    )
                    st.session_state.resources = resources
                    st.session_state.active_file_hash = resources["file_hash"]
                    st.session_state.upload_name = uploaded_file.name
                    st.session_state.messages = []
                st.success("Document is ready.")
            except Exception as exc:
                st.error(f"Could not process the PDF: {exc}")
            finally:
                if temp_path and temp_path.exists():
                    temp_path.unlink()

    if st.session_state.resources:
        st.divider()
        st.subheader("2. Comparison settings")
        top_k = st.slider("Retrieved chunks per system", 1, 10, 5)
        st.caption("Both systems receive the same question and use the same top-K setting.")
        st.divider()
        st.subheader("Document details")
        st.write(f"**File:** {st.session_state.upload_name}")
        st.metric("PDF pages", st.session_state.resources["page_count"])
        st.metric("Text chunks", st.session_state.resources["chunk_count"])
        st.metric("Stored vectors", st.session_state.resources["vector_count"])
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        top_k = 5
        st.info("Upload and process a PDF to start comparing answers.")

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0;">Vector RAG vs Hybrid RAG</h1>
      <p class="muted" style="margin:.45rem 0 0 0;">
        Ask one question and compare answers generated from Vector retrieval
        against Hybrid retrieval (Vector + BM25 + RRF).
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.resources:
    st.info("Upload and process a PDF from the sidebar to begin.")
    st.markdown(
        "- **Vector RAG:** retrieves chunks using semantic similarity from ChromaDB.\n"
        "- **Hybrid RAG:** combines Vector and BM25 results using Reciprocal Rank Fusion.\n"
        "- **Side-by-side comparison:** both systems answer the exact same question.\n"
        "- **Citations:** each answer is shown with its own retrieved source chunks and PDF pages."
    )
else:
    st.caption(f"Active document: **{st.session_state.upload_name}** · Top-K: **{top_k}**")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_comparison(message)

    question = st.chat_input("Ask a question to compare Vector RAG and Hybrid RAG...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Running Vector RAG and Hybrid RAG..."):
                    history = st.session_state.messages[:-1]

                    # Vector-only retrieval (baseline RAG)
                    vector_docs = retrieve(
                        question,
                        st.session_state.resources,
                        top_k=top_k,
                        mode="Vector",
                    )

                    # Hybrid retrieval: Vector + BM25 fused with RRF
                    hybrid_docs = retrieve(
                        question,
                        st.session_state.resources,
                        top_k=top_k,
                        mode="Hybrid",
                    )

                    # Generate an answer independently from each system's context
                    vector_answer = generate_answer(question, vector_docs, history)
                    hybrid_answer = generate_answer(question, hybrid_docs, history)

                    comparison = {
                        "role": "assistant",
                        # History turn: Hybrid's answer, identical for both
                        # systems so the comparison stays fair.
                        "assistant_answer": hybrid_answer,
                        "rag_answer": vector_answer,
                        "rag_sources": make_source_items(vector_docs),
                        "hybrid_answer": hybrid_answer,
                        "hybrid_sources": make_source_items(hybrid_docs),
                    }

                render_comparison(comparison)
                st.session_state.messages.append(comparison)
            except Exception as exc:
                error_message = f"An error occurred while running the comparison: {exc}"
                st.error(error_message)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "assistant_answer": error_message,
                        "rag_answer": error_message,
                        "rag_sources": [],
                        "hybrid_answer": error_message,
                        "hybrid_sources": [],
                    }
                )