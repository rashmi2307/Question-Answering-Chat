"""Load, split, embed, and persist the project's PDF knowledge base."""

import hashlib
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.embeddings import create_embeddings
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY, get_vector_store


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF_DIRECTORY = PROJECT_ROOT / "data" / "knowledge_base"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def embed_query(
    query: str,
    *,
    embeddings: Embeddings | None = None,
) -> list[float]:
    """Convert a customer query into the same embedding space as stored chunks."""
    if not query.strip():
        raise ValueError("query must contain text")

    embedding_client = embeddings if embeddings is not None else create_embeddings()
    return embedding_client.embed_query(query)


def load_and_split_pdfs(
    pdf_directory: str | Path = DEFAULT_PDF_DIRECTORY,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Extract PDF pages and split them into overlapping, searchable chunks."""
    source_directory = Path(pdf_directory).expanduser().resolve()
    if not source_directory.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {source_directory}")
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and chunk_overlap smaller than it")

    pdf_files = sorted(source_directory.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {source_directory}")

    pages: list[Document] = []
    for pdf_path in pdf_files:
        # PyPDFLoader returns one LangChain Document per page, including page metadata.
        pdf_pages = PyPDFLoader(str(pdf_path)).load()
        for page in pdf_pages:
            # Keep a portable source name instead of an absolute machine-specific path.
            page.metadata["source"] = pdf_path.relative_to(source_directory).as_posix()
        pages.extend(pdf_pages)

    if not pages:
        raise ValueError(f"No pages could be extracted from PDFs in {source_directory}")

    # Recursive splitting prefers paragraph/sentence boundaries while bounding chunk size.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text could be extracted from PDFs in {source_directory}")

    logger.info("Loaded %d PDF pages and split them into %d chunks", len(pages), len(chunks))
    return chunks


def _chunk_id(document: Document) -> str:
    """Return a stable ID so rerunning ingestion does not create duplicate chunks."""
    source = document.metadata.get("source", "")
    page = document.metadata.get("page", "")
    start_index = document.metadata.get("start_index", "")
    identity = f"{source}\0{page}\0{start_index}\0{document.page_content}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def ingest_pdfs(
    pdf_directory: str | Path = DEFAULT_PDF_DIRECTORY,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    *,
    embeddings: Embeddings | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Ingest PDFs into Chroma and return the number of chunks processed."""
    chunks = load_and_split_pdfs(
        pdf_directory,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # LangChain asks the configured embedding model to vectorize each chunk as it is added.
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_documents(
        documents=chunks,
        ids=[_chunk_id(chunk) for chunk in chunks],
    )
    logger.info("Stored %d chunks in Chroma at %s", len(chunks), persist_directory)
    return len(chunks)


def remove_pdf_vectors(
    source: str,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    *,
    embeddings: Embeddings | None = None,
) -> int:
    """Delete all Chroma vectors associated with a PDF source name."""
    if not source.strip():
        raise ValueError("source must contain a PDF file name")

    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    stored = vector_store.get(where={"source": source}, include=["metadatas"])
    ids = stored.get("ids", [])
    if ids:
        vector_store.delete(ids=ids)
    return len(ids)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    chunk_count = ingest_pdfs()
    print(f"Processed and stored {chunk_count} PDF chunks.")