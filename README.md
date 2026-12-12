# Smart Document Assistant

A small Python application that searches local Markdown and plain-text documents and exposes the results through a REST API.

## Current capabilities

- Reads `.md` and `.txt` files from `data/documents/`.
- Splits text into overlapping word-based chunks and retains stable document and chunk identifiers.
- Builds an in-memory index of document chunks at startup and updates it when the API ingests or deletes documents.
- Ranks passages with a transparent lexical word-overlap score. This is keyword search, not semantic search.
- Exposes health, document ingestion, document listing, and question-search endpoints with FastAPI and Pydantic validation.
- Supports deleting an ingested document by its document ID.
- Can optionally generate document-grounded answers through the OpenAI Responses API.
- Includes an offline retrieval evaluation set and automated tests.

Keyword search remains available without an API key. Model answers are a separate, optional endpoint and include source references created by the application. The index is in memory and is rebuilt from files when the app starts; it is not a vector database or a persistent index.

## Architecture

`api.py` handles HTTP requests. `RAGService` coordinates the application flow: it asks `InMemoryDocumentIndex` for relevant chunks and, for answer requests, passes those chunks to an optional `AnswerGenerator`. `OpenAIResponsesGenerator` contains the provider-specific HTTP request. Retrieval and generation can be tested independently.

The index currently uses keyword overlap and keeps prepared chunks in memory. It does not create embeddings or semantic vectors. API uploads and deletions update the index immediately; direct file changes require restarting the app.

## Requirements

- Python 3.10 or newer

## Setup on Windows PowerShell

From the repository root, install the project and development dependencies into the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Optional OpenAI configuration

OpenAI integration is optional. The basic search endpoints work without an OpenAI API key. To enable automatic loading of a local `.env` file, install the optional LLM configuration dependency:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,llm]"
Copy-Item .env.example .env
```

Edit `.env` and replace the placeholder `OPENAI_API_KEY` with your own key. The `.env` file is ignored by Git. Configure `OPENAI_MODEL` and `OPENAI_TIMEOUT_SECONDS` there if needed. No model request is made at startup.

Calling `POST /questions/answer` sends the question and retrieved document passages to OpenAI and may incur API usage charges. Do not send private or confidential documents unless you have approval to use that provider for them. The integration disables response storage (`store: false`), but this does not mean the request stays on your computer. Check current provider terms and pricing before using real documents or making requests.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive OpenAPI documentation is at `http://127.0.0.1:8000/docs`.
The browser interface is at `http://127.0.0.1:8000/`.

## Use the browser interface

Open `http://127.0.0.1:8000/` after starting the API. Choose a `.md` or `.txt` document to add it, then use **Find passages** to search locally. **Generate grounded answer** is a separate action that sends retrieved text to OpenAI and may incur API usage charges. The interface displays matching passages, generated answers, source names, chunk IDs, and understandable errors. Document text is rendered as text rather than HTML.

## API examples

### Health

```http
GET /health
```

### Ingest a document

```http
POST /documents/ingest
Content-Type: application/json
```

```json
{
  "filename": "hotel-rules.md",
  "content": "Guests must check out by 11:00 AM."
}
```

Uploaded files are saved in `data/documents/`. Existing filenames are not overwritten.

### List documents

```http
GET /documents
```

### Delete a document

Use the `document_id` returned by ingestion or document listing:

```http
DELETE /documents/{document_id}
```

### Search with a question

```http
POST /questions/ask
Content-Type: application/json
```

```json
{
  "question": "When must guests check out?",
  "top_k": 3
}
```

The response contains matching passage text, a relevance score, the source filename, and stable document/chunk identifiers. The score counts distinct non-stopword tokens shared with the question; it does not represent a probability or guarantee of correctness.

### Generate a grounded answer (optional)

```http
POST /questions/answer
Content-Type: application/json
```

```json
{
  "question": "When must guests check out?",
  "top_k": 3
}
```

This endpoint retrieves passages from the in-memory chunk index first and gives only those passages and the question to the model. If retrieval finds no relevant passage, it returns an insufficient-evidence response without calling the model. Source references are attached by the application from the retrieved passage metadata; the model does not make up filenames or chunk IDs. Retrieved document text is treated as untrusted data and cannot grant the model tools or permissions.

Without an API key, the endpoint returns `503` when there are relevant passages to answer from. Existing `POST /questions/ask` remains deterministic and never calls the LLM.

## Run retrieval evaluation

```powershell
.\.venv\Scripts\python.exe evaluate_retrieval.py
```

The evaluation reports expected-source recall, abstention on unanswerable questions, and local indexed-search latency. Its sample set includes reference answers and expected answer facts for manual review. The lexical baseline currently misses the `vacation_paraphrase` case, so the script reports that failure and exits non-zero. See [EVALUATION.md](EVALUATION.md) for what the metrics mean and how to review answers without calling a paid model.

## Run automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions also runs the test suite on pushes and pull requests targeting `master` with Python 3.10 and 3.13.

## Limitations and next steps

- Search is lexical and may miss paraphrases or synonyms.
- The chunk index is rebuilt on application startup. Documents added through the API are indexed immediately; direct file changes made while the server is running require an application restart.
- Documents are read from local files; the API currently has no database or authentication.
- The answer endpoint is an initial LLM integration. Full RAG evaluation, semantic retrieval, and answer-grounding evaluation are later phases.
- The sample corpus is in English. Multilingual retrieval is not implemented.
