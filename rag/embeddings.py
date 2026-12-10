"""Configure the embedding model used by the RAG pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "gemini-embedding-001"


def create_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create Google's embedding client from the project's local environment."""
    # Load the project .env explicitly so the command works from any directory.
    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to the project .env file "
            "or set it in your environment before ingesting PDFs."
        )

    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)