"""Focused tests for PDF loading, chunking, and persistent Chroma ingestion."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag.ingestion import (
    DEFAULT_PDF_DIRECTORY,
    embed_query,
    ingest_pdfs,
    load_and_split_pdfs,
    remove_pdf_vectors,
)
from rag.retriever import (
    NO_RELEVANT_ANSWER,
    generate_answer_with_sources,
    generate_answer,
    retrieve_chunks,
    retrieve_relevant_chunks,
    search_chunks,
)
from rag.vector_store import get_vector_store


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LocalTestEmbeddings(Embeddings):
    """Small deterministic embeddings keep tests independent of Google credentials."""

    @staticmethod
    def _embed(text: str) -> list[float]:
        return [float((sum(text.encode("utf-8")) + index) % 101) for index in range(8)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def run_persistent_ingestion_check(persist_directory: str) -> None:
    """Run Chroma checks in a child process so Windows can release its open files."""
    embeddings = LocalTestEmbeddings()
    first_count = ingest_pdfs(
        DEFAULT_PDF_DIRECTORY,
        persist_directory,
        embeddings=embeddings,
        chunk_size=500,
        chunk_overlap=50,
    )
    first_ids = get_vector_store(persist_directory, embeddings=embeddings).get()["ids"]

    second_count = ingest_pdfs(
        DEFAULT_PDF_DIRECTORY,
        persist_directory,
        embeddings=embeddings,
        chunk_size=500,
        chunk_overlap=50,
    )
    stored_ids = get_vector_store(persist_directory, embeddings=embeddings).get()["ids"]
    print(json.dumps((first_count, first_ids, second_count, stored_ids)))


def run_persistent_search_check(persist_directory: str) -> None:
    """Run Chroma search in a child process so Windows can release its open files."""
    embeddings = LocalTestEmbeddings()
    query = "Can I return my laptop?"
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_texts(
        [query],
        metadatas=[{"source": "return_policy.pdf", "page": 2}],
    )
    results = search_chunks(
        query,
        persist_directory,
        embeddings=embeddings,
        k=1,
    )
    document, distance = results[0]
    print(json.dumps((document.page_content, document.metadata, distance)))


def run_persistent_retrieval_check(persist_directory: str) -> None:
    """Run top-chunk selection in a child process so Windows releases Chroma files."""
    embeddings = LocalTestEmbeddings()
    query = "Can I return my laptop?"
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_texts(
        [query, "Can I return my phone?", "What is the shipping time?"],
        metadatas=[
            {"source": "return_policy.pdf", "page": 2},
            {"source": "return_policy.pdf", "page": 3},
            {"source": "shipping_policy.pdf", "page": 1},
        ],
    )
    documents = retrieve_chunks(
        query,
        persist_directory,
        embeddings=embeddings,
        k=2,
    )
    print(json.dumps([
        (document.page_content, document.metadata)
        for document in documents
    ]))


def run_persistent_relevance_check(persist_directory: str) -> None:
    """Run relevance filtering in a child process so Windows releases Chroma files."""
    embeddings = LocalTestEmbeddings()
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_texts(
        ["Can I return my laptop?"],
        metadatas=[{"source": "return_policy.pdf", "page": 2}],
    )
    exact = retrieve_relevant_chunks(
        "Can I return my laptop?",
        persist_directory,
        embeddings=embeddings,
        k=1,
        max_distance=0.0,
    )
    unrelated = retrieve_relevant_chunks(
        "What is the weather today?",
        persist_directory,
        embeddings=embeddings,
        k=1,
        max_distance=0.0,
    )
    print(json.dumps((
        [document.page_content for document in exact],
        [document.page_content for document in unrelated],
    )))


def run_persistent_remove_check(persist_directory: str) -> None:
    """Run source-vector deletion in a child process."""
    embeddings = LocalTestEmbeddings()
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_texts(
        ["Return policy", "Shipping policy"],
        metadatas=[
            {"source": "return_policy.pdf", "page": 0},
            {"source": "shipping_policy.pdf", "page": 0},
        ],
    )
    removed_count = remove_pdf_vectors(
        "return_policy.pdf",
        persist_directory,
        embeddings=embeddings,
    )
    remaining = vector_store.get(where={"source": "shipping_policy.pdf"})
    print(json.dumps((removed_count, len(remaining["ids"]))))


def run_persistent_workflow_check(persist_directory: str) -> None:
    """Run the complete RAG workflow in a child process."""
    embeddings = LocalTestEmbeddings()
    vector_store = get_vector_store(persist_directory, embeddings=embeddings)
    vector_store.add_texts(
        ["Products can be returned within 7 days."],
        metadatas=[{"source": "return_policy.pdf", "page": 0}],
    )

    def respond(prompt: str) -> AIMessage:
        if "Products can be returned within 7 days." not in prompt:
            raise AssertionError("retrieved context was not supplied to the model")
        return AIMessage(content="Products can be returned within 7 days.")

    relevant_chunks = retrieve_relevant_chunks(
        "Products can be returned within 7 days.",
        persist_directory,
        embeddings=embeddings,
        k=1,
        max_distance=0.0,
    )
    relevant = generate_answer_with_sources(
        "Products can be returned within 7 days.",
        relevant_chunks,
        chat_model=RunnableLambda(respond),
    )

    unrelated_chunks = retrieve_relevant_chunks(
        "What is the weather today?",
        persist_directory,
        embeddings=embeddings,
        k=1,
        max_distance=0.0,
    )
    unrelated = generate_answer_with_sources(
        "What is the weather today?",
        unrelated_chunks,
        chat_model=RunnableLambda(
            lambda _: (_ for _ in ()).throw(
                AssertionError("chat model should not be called")
            )
        ),
    )
    print(json.dumps((
        relevant.answer,
        [
            (reference.source, reference.page)
            for reference in relevant.sources
        ],
        unrelated.answer,
        [
            (reference.source, reference.page)
            for reference in unrelated.sources
        ],
    )))


class TestPdfIngestion(unittest.TestCase):
    def test_embeds_customer_query_with_the_configured_embedding_interface(self) -> None:
        embeddings = LocalTestEmbeddings()
        query = "Can I return my laptop?"

        self.assertEqual(
            embed_query(query, embeddings=embeddings),
            embeddings.embed_query(query),
        )

    def test_rejects_blank_customer_query(self) -> None:
        with self.assertRaisesRegex(ValueError, "query must contain text"):
            embed_query("   ", embeddings=LocalTestEmbeddings())

    def test_searches_chroma_with_the_customer_query_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_search_check; "
                        "run_persistent_search_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            document_content, metadata, distance = json.loads(
                result.stdout.strip().splitlines()[-1]
            )

        self.assertEqual(document_content, "Can I return my laptop?")
        self.assertEqual(metadata["source"], "return_policy.pdf")
        self.assertEqual(metadata["page"], 2)
        self.assertGreaterEqual(distance, 0.0)

    def test_rejects_non_positive_search_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "k must be positive"):
            search_chunks(
                "Can I return my laptop?",
                embeddings=LocalTestEmbeddings(),
                k=0,
            )

    def test_retrieves_only_the_top_ranked_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_retrieval_check; "
                        "run_persistent_retrieval_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            retrieved = json.loads(result.stdout.strip().splitlines()[-1])

        self.assertEqual(len(retrieved), 2)
        self.assertEqual(retrieved[0][0], "Can I return my laptop?")
        self.assertEqual(retrieved[0][1]["source"], "return_policy.pdf")
        self.assertEqual(retrieved[0][1]["page"], 2)

    def test_filters_chunks_that_exceed_the_relevance_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_relevance_check; "
                        "run_persistent_relevance_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            exact, unrelated = json.loads(
                result.stdout.strip().splitlines()[-1]
            )

        self.assertEqual(exact, ["Can I return my laptop?"])
        self.assertEqual(unrelated, [])

    def test_rejects_negative_relevance_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_distance must be non-negative"):
            retrieve_relevant_chunks(
                "Can I return my laptop?",
                embeddings=LocalTestEmbeddings(),
                max_distance=-0.1,
            )

    def test_removes_only_vectors_for_the_selected_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_remove_check; "
                        "run_persistent_remove_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            removed_count, remaining_count = json.loads(
                result.stdout.strip().splitlines()[-1]
            )

        self.assertEqual(removed_count, 1)
        self.assertEqual(remaining_count, 1)

    def test_generates_answer_from_supplied_context(self) -> None:
        captured_prompts: list[str] = []

        def respond(prompt: str) -> AIMessage:
            captured_prompts.append(prompt)
            return AIMessage(content="Products can be returned within 7 days.")

        answer = generate_answer(
            "Can I return my laptop?",
            [
                Document(
                    page_content="Products can be returned within 7 days.",
                    metadata={"source": "return_policy.pdf", "page": 0},
                )
            ],
            chat_model=RunnableLambda(respond),
        )

        self.assertEqual(answer, "Products can be returned within 7 days.")
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("Can I return my laptop?", captured_prompts[0])
        self.assertIn(
            "Products can be returned within 7 days.",
            captured_prompts[0],
        )

    def test_extracts_text_from_structured_chat_response(self) -> None:
        answer = generate_answer(
            "Can I return my laptop?",
            [
                Document(
                    page_content="Products can be returned within 7 days.",
                    metadata={"source": "return_policy.pdf", "page": 0},
                )
            ],
            chat_model=RunnableLambda(
                lambda _: AIMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Products can be returned within 7 days.",
                            "extras": {},
                        }
                    ]
                )
            ),
        )

        self.assertEqual(answer, "Products can be returned within 7 days.")

    def test_returns_safe_fallback_without_relevant_chunks(self) -> None:
        answer = generate_answer(
            "What is the weather today?",
            [],
            chat_model=RunnableLambda(
                lambda _: (_ for _ in ()).throw(
                    AssertionError("chat model should not be called")
                )
            ),
        )

        self.assertEqual(answer, NO_RELEVANT_ANSWER)

    def test_returns_unique_pdf_source_references(self) -> None:
        chunks = [
            Document(
                page_content="Products can be returned within 7 days.",
                metadata={"source": "return_policy.pdf", "page": 0},
            ),
            Document(
                page_content="Eligibility conditions apply.",
                metadata={"source": "return_policy.pdf", "page": 0},
            ),
            Document(
                page_content="Returns require the original receipt.",
                metadata={"source": "return_policy.pdf", "page": 1},
            ),
        ]

        result = generate_answer_with_sources(
            "Can I return my laptop?",
            chunks,
            chat_model=RunnableLambda(
                lambda _: AIMessage(content="Products can be returned within 7 days.")
            ),
        )

        self.assertEqual(result.answer, "Products can be returned within 7 days.")
        self.assertEqual(
            [(reference.source, reference.page) for reference in result.sources],
            [("return_policy.pdf", 1), ("return_policy.pdf", 2)],
        )

    def test_complete_rag_workflow_for_relevant_and_unrelated_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_workflow_check; "
                        "run_persistent_workflow_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            relevant_answer, relevant_sources, unrelated_answer, unrelated_sources = (
                json.loads(result.stdout.strip().splitlines()[-1])
            )

        self.assertEqual(
            relevant_answer,
            "Products can be returned within 7 days.",
        )
        self.assertEqual(relevant_sources, [["return_policy.pdf", 1]])
        self.assertEqual(unrelated_answer, NO_RELEVANT_ANSWER)
        self.assertEqual(unrelated_sources, [])

    def test_loads_and_splits_existing_pdfs_with_source_metadata(self) -> None:
        chunks = load_and_split_pdfs(DEFAULT_PDF_DIRECTORY, chunk_size=500, chunk_overlap=50)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk.page_content) <= 500 for chunk in chunks))
        self.assertTrue(all(chunk.metadata.get("source", "").endswith(".pdf") for chunk in chunks))
        self.assertTrue(all("page" in chunk.metadata for chunk in chunks))

    def test_rejects_directory_without_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(FileNotFoundError):
                load_and_split_pdfs(temporary_directory)

    def test_ingestion_persists_chunks_and_is_repeatable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            persist_directory = Path(temporary_directory) / "chroma"
            environment = os.environ.copy()
            test_directory = str(Path(__file__).resolve().parent)
            existing_python_path = environment.get("PYTHONPATH", "")
            environment["PYTHONPATH"] = os.pathsep.join(
                path for path in (test_directory, existing_python_path) if path
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; "
                        "from test_rag import run_persistent_ingestion_check; "
                        "run_persistent_ingestion_check(sys.argv[1])"
                    ),
                    str(persist_directory),
                ],
                check=True,
                capture_output=True,
                cwd=PROJECT_ROOT,
                env=environment,
                text=True,
            )
            first_count, first_ids, second_count, stored_ids = json.loads(
                result.stdout.strip().splitlines()[-1]
            )

        self.assertGreater(first_count, 0)
        self.assertEqual(second_count, first_count)
        self.assertEqual(len(first_ids), first_count)
        self.assertEqual(len(stored_ids), first_count)


if __name__ == "__main__":
    unittest.main()