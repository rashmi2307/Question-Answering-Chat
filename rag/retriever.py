"""Retrieve relevant Chroma chunks and generate grounded answers."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from rag.embeddings import create_embeddings
from rag.ingestion import embed_query
from rag.vector_store import DEFAULT_PERSIST_DIRECTORY, get_vector_store


DEFAULT_MAX_DISTANCE = 0.75
CHAT_MODEL = "gemini-2.5-flash"
NO_RELEVANT_ANSWER = (
    "I cannot find a reliable answer in the uploaded documents."
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_chat_model() -> ChatGoogleGenerativeAI:
    """Create Google's chat model from the project's local environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to the project .env file "
            "or set it in your environment before generating answers."
        )
    return ChatGoogleGenerativeAI(model=CHAT_MODEL)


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


def generate_answer(
    query: str,
    chunks: list[Document],
    *,
    chat_model: Runnable | None = None,
) -> str:
    """Generate an answer using only the supplied relevant chunks."""
    if not query.strip():
        raise ValueError("query must contain text")
    if not chunks:
        return NO_RELEVANT_ANSWER

    context = "\n\n".join(
        f"Context {index}:\n{chunk.page_content}"
        for index, chunk in enumerate(chunks, start=1)
    )
    prompt = (
        "Answer the customer query using only the provided context. "
        "Do not use outside knowledge or invent information. "
        "If the context does not contain a reliable answer, say exactly: "
        f'"{NO_RELEVANT_ANSWER}"\n\n'
        f"{context}\n\n"
        f"Customer query:\n{query}\n\n"
        "Answer:"
    )

    model = chat_model if chat_model is not None else create_chat_model()
    response = model.invoke(prompt)
    if isinstance(response, BaseMessage):
        if isinstance(response.content, str):
            return response.content
        raise TypeError("chat model returned non-text content")
    if isinstance(response, str):
        return response
    raise TypeError("chat model returned an unsupported response")
