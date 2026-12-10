"""Create the persistent Chroma vector store used by document ingestion."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag.embeddings import create_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PERSIST_DIRECTORY = PROJECT_ROOT / ".chroma_db"
COLLECTION_NAME = "support_knowledge_base"


def get_vector_store(
    persist_directory: str | Path | None = None,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Open (or create) the on-disk Chroma collection."""
    # Chroma stores both vectors and their source text/metadata in this directory.
    storage_path = Path(persist_directory or DEFAULT_PERSIST_DIRECTORY).resolve()
    storage_path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=(
            embeddings if embeddings is not None else create_embeddings()
        ),
        persist_directory=str(storage_path),
    )