"""Standalone chatbot interface for the SupportQI RAG workflow."""

import os
import sys
from pathlib import Path
from typing import Any

# Add the project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from rag.ingestion import (
    DEFAULT_PDF_DIRECTORY,
    ingest_pdfs,
    remove_pdf_vectors,
)

from rag.retriever import (
    NO_RELEVANT_ANSWER,
    generate_answer_with_sources,
    retrieve_relevant_chunks,
)
from rag.vector_store import get_vector_store


def configure_google_api_key() -> None:
    """Use a Streamlit secret when no API key is already in the environment."""
    if os.getenv("GOOGLE_API_KEY"):
        return

    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY")
    except StreamlitSecretNotFoundError:
        return

    if secret_key:
        os.environ["GOOGLE_API_KEY"] = secret_key


def ensure_knowledge_base_indexed() -> int:
    """Index the tracked PDFs when the deployed vector database is empty."""
    vector_store = get_vector_store()
    stored_ids = vector_store.get(include=[]).get("ids", [])
    if stored_ids:
        return 0
    return ingest_pdfs()


def save_uploaded_pdfs(uploaded_files: list[Any]) -> list[str]:
    """Save uploaded PDFs and return their file names."""
    DEFAULT_PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    saved_names: list[str] = []
    for uploaded_file in uploaded_files:
        file_name = Path(uploaded_file.name).name
        if not file_name.lower().endswith(".pdf"):
            raise ValueError(f"Only PDF files are supported: {file_name}")
        destination = DEFAULT_PDF_DIRECTORY / file_name
        destination.write_bytes(uploaded_file.getvalue())
        saved_names.append(file_name)
    return saved_names


def index_existing_pdfs() -> int:
    """Ingest the PDFs already stored in the knowledge-base directory."""
    return ingest_pdfs()


def index_uploaded_pdfs(uploaded_files: list[Any]) -> int:
    """Replace vectors for uploaded file names and ingest the current PDFs."""
    saved_names = save_uploaded_pdfs(uploaded_files)
    for file_name in saved_names:
        remove_pdf_vectors(file_name)
    return ingest_pdfs()


def remove_document(file_name: str) -> int:
    """Delete a PDF's vectors and remove the PDF file."""
    removed_vectors = remove_pdf_vectors(file_name)
    pdf_path = DEFAULT_PDF_DIRECTORY / file_name
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {file_name}")
    pdf_path.unlink()
    return removed_vectors


def render_sources(sources: list[tuple[str, int]]) -> None:
    """Render PDF/page source references."""
    if sources:
        for source, page in sources:
            st.caption(f"Source: `{source}`, page {page}")
    else:
        st.caption("No source references were found.")


def answer_question(query: str) -> tuple[str, list[tuple[str, int]]]:
    """Run retrieval, relevance filtering, generation, and source extraction."""
    chunks = retrieve_relevant_chunks(query)
    if not chunks:
        ensure_knowledge_base_indexed()
        chunks = retrieve_relevant_chunks(query)
    result = generate_answer_with_sources(query, chunks)
    sources = [(reference.source, reference.page) for reference in result.sources]
    return result.answer, sources


st.set_page_config(
    page_title="Question Answering Chat",
    page_icon="📚",
    layout="wide",
)

configure_google_api_key()

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 5rem; }
    [data-testid="stChatInput"] textarea { font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Knowledge base")
    st.caption("Upload PDFs or remove documents from the current knowledge base.")

    existing_pdfs = sorted(DEFAULT_PDF_DIRECTORY.glob("*.pdf"))
    if existing_pdfs:
        for pdf_path in existing_pdfs:
            columns = st.columns([4, 1])
            with columns[0]:
                st.write(pdf_path.name)
            with columns[1]:
                if st.button(
                    "Remove",
                    key=f"remove_{pdf_path.name}",
                    help=f"Remove {pdf_path.name}",
                ):
                    try:
                        remove_document(pdf_path.name)
                        st.success(f"Removed {pdf_path.name}.")
                        st.rerun()
                    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                        st.error(str(error))
    else:
        st.info("No existing PDFs were found.")

    if st.button("Index existing PDFs", use_container_width=True):
        try:
            with st.spinner("Indexing existing PDFs..."):
                chunk_count = index_existing_pdfs()
            st.success(f"Indexed {chunk_count} chunks.")
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.error(str(error))

    st.divider()
    uploaded_files = st.file_uploader(
        "Add PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Add and index PDFs", use_container_width=True):
        if not uploaded_files:
            st.warning("Select at least one PDF.")
        else:
            try:
                with st.spinner("Saving and indexing PDFs..."):
                    chunk_count = index_uploaded_pdfs(uploaded_files)
                st.success(f"Indexed {chunk_count} chunks.")
                st.rerun()
            except (OSError, RuntimeError, ValueError) as error:
                st.error(str(error))

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Question Answering Chat")
st.caption(
    "Ask questions about your uploaded PDF documents. "
    "Answers are grounded in the knowledge base."
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            render_sources(message["sources"])

query = st.chat_input("Ask a question about your documents...")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge base..."):
                answer, sources = answer_question(query)
            if answer == NO_RELEVANT_ANSWER:
                st.warning(answer)
            else:
                st.write(answer)
            render_sources(sources)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
            }
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        with st.chat_message("assistant"):
            st.error(str(error))
