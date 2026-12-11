"""Search the persistent Chroma collection with a customer query embedding."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.embeddings import create_embeddings
from rag.ingestion import embed_query
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY, get_vector_store


DEFAULT_MAX_DISTANCE = 0.75


def search_chunks(
    query: str,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    *,
    embeddings: Embeddings | None = None,
    k: int = 4,
) -> list[tuple[Document, float]]:
    """Embed a customer query and return the closest Chroma chunks with distances."""
    if k <= 0:
        raise ValueError("k must be positive")

    embedding_client = embeddings if embeddings is not None else create_embeddings()
    query_embedding = embed_query(query, embeddings=embedding_client)
    vector_store = get_vector_store(persist_directory, embeddings=embedding_client)
    return vector_store.similarity_search_by_vector_with_relevance_scores(
        query_embedding,
        k=k,
    )


def retrieve_chunks(
    query: str,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    *,
    embeddings: Embeddings | None = None,
    k: int = 4,
) -> list[Document]:
    """Return the top-ranked Chroma chunks for a customer query."""
    ranked_chunks = search_chunks(
        query,
        persist_directory,
        embeddings=embeddings,
        k=k,
    )
    ranked_chunks.sort(key=lambda result: result[1])
    return [document for document, _ in ranked_chunks]


def retrieve_relevant_chunks(
    query: str,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    *,
    embeddings: Embeddings | None = None,
    k: int = 4,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> list[Document]:
    """Return chunks within the configured maximum Chroma distance."""
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative")

    ranked_chunks = search_chunks(
        query,
        persist_directory,
        embeddings=embeddings,
        k=k,
    )
    ranked_chunks.sort(key=lambda result: result[1])
    return [
        document
        for document, distance in ranked_chunks
        if distance <= max_distance
    ]
