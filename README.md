# Question Answering Chat

Question Answering Chat is a document-grounded question-answering application
built with LangChain, Google Gemini, ChromaDB, and Streamlit.

The application:

- Loads PDF documents from `data\knowledge_base`.
- Splits PDF text into searchable chunks.
- Creates embeddings with Google's `gemini-embedding-001` model.
- Stores vectors, text, and source metadata in a persistent ChromaDB collection.
- Retrieves relevant chunks for a customer question.
- Generates answers with Google's `gemini-2.5-flash` chat model.
- Displays PDF source names and page numbers.
- Returns a safe fallback when no relevant document information is found.

## Requirements

- Windows
- Python 3.10 or newer
- A Google API key with access to the configured Gemini models

## Setup

Run all commands from the project root directory.

### 1. Create the virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.venv\Scripts\activate.bat
```

### 3. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 4. Install the requirements

```powershell
python -m pip install -r requirements.txt
```

### 5. Add the Google API key

Create a `.env` file in the project root and add:

```text
GOOGLE_API_KEY=your_google_api_key
```

Do not commit the `.env` file or expose your API key.

### Deploy to Streamlit Community Cloud

The `.env` file is not uploaded to GitHub, so the deployed app needs a separate
secret:

1. Open your app in Streamlit Community Cloud.
2. Go to **Settings > Secrets**.
3. Add:

   ```toml
   GOOGLE_API_KEY="your_google_api_key"
   ```

4. Save the secret and reboot the app.

The app reads `GOOGLE_API_KEY` from the deployment secret when it is not already
set in the environment. Keep the real key out of the repository and use a
different key for local development if the key is ever exposed.

The app checks for an empty vector database when a query has no relevant
chunks. If the database is empty, it automatically indexes the PDFs in
`data\knowledge_base`. This restores answers after a Streamlit Cloud reboot,
when the ignored `.chroma_db` directory is recreated.

## Run Question Answering Chat

After activating the virtual environment:

```powershell
python -m streamlit run app\streamlit_app.py
```

Or run it directly with the existing virtual environment:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Open the local URL shown by Streamlit, normally:

```text
http://localhost:8501
```

## Implementation preview

![Question Answering Chat interface](Images/Screenshot%202026-12-12%20012919.png)

### Using the chatbot interface

1. In the sidebar, confirm the existing PDFs listed under
   `data\knowledge_base`.
2. Click **Index existing PDFs** to ingest them into ChromaDB.
3. To add documents, upload one or more PDFs and click **Add and index PDFs**.
4. To remove a document, click **Remove** beside its PDF name in the sidebar.
5. Enter a customer question in the chat box and press Enter, such as:

   ```text
   Can I return my laptop?
   ```

6. Review the generated answer and its PDF/page source references.
7. Use **Clear chat** in the sidebar to start a new conversation.

For a question unrelated to the uploaded documents, the application displays:

```text
I cannot find a reliable answer in the uploaded documents.
```

## Ingest PDFs from the command line

To ingest the existing PDFs without using Streamlit:

```powershell
python -m rag.ingestion
```

The ingestion command:

- Loads PDFs from `data\knowledge_base`.
- Splits text into chunks of 1,000 characters with 200 characters of overlap.
- Creates embeddings with `gemini-embedding-001`.
- Stores vectors, original text, and PDF/page metadata in `.chroma_db`.
- Uses stable chunk IDs so rerunning ingestion does not duplicate unchanged
  chunks.

## Run tests

Run the focused RAG test suite:

```powershell
python -m unittest discover -s tests -p test_rag.py
```

Or use the existing virtual environment directly:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag.py
```

The tests cover:

- PDF loading and chunking
- Query embedding
- ChromaDB search
- Top-chunk selection
- Relevance filtering
- Grounded answer generation
- PDF/page source references
- Safe fallback for unrelated questions
- Complete relevant and unrelated RAG workflows

## Project structure

```text
app\
  streamlit_app.py       Question Answering Chat interface
rag\
  embeddings.py          Google embedding model configuration
  ingestion.py           PDF loading, chunking, and ChromaDB ingestion
  retriever.py           Retrieval, relevance filtering, answer generation,
                         and source references
  vector_store.py        Persistent ChromaDB collection configuration
data\
  knowledge_base\        Existing PDF documents
tests\
  test_rag.py            Focused RAG tests
.chroma_db\              Persistent vector database
requirements.txt         Python dependencies
```

## Manual verification checklist

1. Start the Streamlit application.
2. Index the existing PDFs.
3. Ask a question supported by the PDFs.
4. Confirm the answer is grounded in the documents.
5. Confirm the displayed source includes a PDF filename and page number.
6. Ask a question unrelated to the PDFs.
7. Confirm the application displays the safe fallback instead of inventing an
   answer.
