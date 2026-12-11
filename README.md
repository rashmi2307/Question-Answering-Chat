Virtual Environment Creation
python -m venv .venv
.venv\Scripts\activate.bat

Install Requirements
python -m pip install -r requirements.txt
python.exe -m pip install --upgrade pip

PDF document ingestion
1. Add GOOGLE_API_KEY to the project .env file (or set it in your environment).
2. Run: python -m rag.ingestion

The ingestion command loads each PDF in data/knowledge_base with LangChain's
PyPDFLoader, extracts page text and metadata, and splits it into 1,000-character
chunks with 200 characters of overlap. LangChain's Google GenAI embedding model
converts each chunk into a vector. Chroma saves the vector, original chunk text,
and page/source metadata in .chroma_db so the knowledge base persists across runs.
Chunk IDs are stable, so rerunning ingestion does not add duplicate unchanged
chunks. To run ingestion tests without a Google API key, run:
python -m unittest discover -s tests -p test_rag.py

Validation run
The focused RAG test suite was also run with the project virtual environment:
.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag.py

The validation run completed with 5 tests passing.