"""Standalone Streamlit interface for the SupportQI RAG workflow."""

from pathlib import Path

import streamlit as st

from rag.ingestion import DEFAULT_PDF_DIRECTORY, ingest_pdfs
from rag.retriever import (
    NO_RELEVANT_ANSWER,
    generate_answer_with_sources,
    retrieve_relevant_chunks,
)


def save_uploaded_pdfs(uploaded_files: list[object]) -> None:
    """Save uploaded PDFs to the project's knowledge-base directory."""
    DEFAULT_PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for uploaded_file in uploaded_files:
        file_name = Path(uploaded_file.name).name
        if not file_name.lower().endswith(".pdf"):
            raise ValueError(f"Only PDF files are supported: {file_name}")
        destination = DEFAULT_PDF_DIRECTORY / file_name
        destination.write_bytes(uploaded_file.getvalue())


def index_existing_pdfs() -> None:
    """Ingest the PDFs already stored in the knowledge-base directory."""
    chunk_count = ingest_pdfs()
    st.success(f"Indexed {chunk_count} chunks from the existing PDFs.")


def index_uploaded_pdfs(uploaded_files: list[object]) -> None:
    """Save and ingest PDFs selected in the uploader."""
    save_uploaded_pdfs(uploaded_files)
    chunk_count = ingest_pdfs()
    st.success(f"Saved and indexed {chunk_count} chunks from the uploaded PDFs.")


def ask_question(query: str) -> None:
    """Run the complete RAG workflow and display its answer and sources."""
    if not query.strip():
        st.warning("Enter a customer question.")
        return

    with st.spinner("Searching the knowledge base..."):
        chunks = retrieve_relevant_chunks(query)
        result = generate_answer_with_sources(query, chunks)

    st.subheader("Answer")
    if result.answer == NO_RELEVANT_ANSWER:
        st.warning(result.answer)
    else:
        st.write(result.answer)

    st.subheader("Sources")
    if result.sources:
        for reference in result.sources:
            st.write(f"- `{reference.source}`, page {reference.page}")
    else:
        st.caption("No source references were found.")


st.set_page_config(page_title="SupportQI RAG", page_icon="📚", layout="wide")
st.title("SupportQI - Standalone RAG")
st.write(
    "Upload PDFs or use the existing knowledge-base PDFs, then ask a question "
    "about their contents."
)

with st.sidebar:
    st.header("Knowledge base")

    existing_pdfs = sorted(DEFAULT_PDF_DIRECTORY.glob("*.pdf"))
    if existing_pdfs:
        st.write("Existing PDFs:")
        for pdf_path in existing_pdfs:
            st.write(f"- `{pdf_path.name}`")
    else:
        st.info("No existing PDFs were found.")

    if st.button("Index existing PDFs"):
        try:
            with st.spinner("Indexing existing PDFs..."):
                index_existing_pdfs()
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.error(str(error))

    st.divider()
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Save and index uploaded PDFs"):
        if not uploaded_files:
            st.warning("Select at least one PDF.")
        else:
            try:
                with st.spinner("Saving and indexing uploaded PDFs..."):
                    index_uploaded_pdfs(uploaded_files)
            except (OSError, RuntimeError, ValueError) as error:
                st.error(str(error))

st.header("Ask a question")
query = st.text_input(
    "Customer question",
    placeholder="Can I return my laptop?",
)
if st.button("Get answer", type="primary"):
    try:
        ask_question(query)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        st.error(str(error))