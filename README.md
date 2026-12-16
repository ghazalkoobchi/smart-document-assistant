# Smart Document Assistant

A small Python application that searches local Markdown and plain-text documents and exposes the results through a REST API.

## Current capabilities

- Reads `.md` and `.txt` files from `data/documents/`.
- Splits text into overlapping word-based chunks and retains stable document and chunk identifiers.
- Stores prepared document chunks in a local SQLite index and synchronizes it with source files at startup.
- Ranks passages with a transparent lexical word-overlap score. This is keyword search, not semantic search.
- Exposes health, document ingestion, document listing, and question-search endpoints with FastAPI and Pydantic validation.
- Supports deleting an ingested document by its document ID.
- Can optionally generate document-grounded answers through the OpenAI Responses API.
- Includes an offline retrieval evaluation set and automated tests.

Keyword search remains available without an API key. Model answers are a separate, optional endpoint and include source references created by the application. The SQLite database stores derived chunks and identifiers; original documents remain local `.md` and `.txt` files. Neither is committed to Git. SQLite uses Python's standard library and adds no third-party dependency.

## Architecture

The Python application lives in `src/smart_document_assistant/`. `api.py` handles HTTP requests. `RAGService` coordinates the application flow: it asks `SQLiteDocumentIndex` for relevant chunks and, for answer requests, passes those chunks to an optional `AnswerGenerator`. `OpenAIResponsesGenerator` contains the provider-specific HTTP request. Retrieval and generation can be tested independently. Tests live in `tests/`, sample documents and evaluation data in `data/`, and browser assets beside the application package in `src/smart_document_assistant/static/`.

The index currently uses keyword overlap and persists prepared chunks in SQLite. It does not create embeddings or semantic vectors. API uploads and deletions update the index immediately; direct file changes are synchronized when the app restarts. The database is stored at `data/document-index.sqlite3` and is ignored by Git.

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

For local API protection, set both `API_BASIC_USERNAME` and `API_BASIC_PASSWORD` in `.env`. The browser and API then require HTTP Basic credentials. Leave both blank only for a trusted, local development setup. If Docker Compose is used, pass `.env` to the service with `env_file: .env`; bind the published port to `127.0.0.1` for local-only access.

Calling `POST /questions/answer` sends the question and retrieved document passages to OpenAI and may incur API usage charges. Before sending, the app masks common API keys, credential assignments, private-key blocks, and email addresses. This is a limited pattern-based filter, not a guarantee that every sensitive value is detected. Do not send private or confidential documents unless you have approval to use that provider for them. The integration disables response storage (`store: false`), but this does not mean the request stays on your computer. Check current provider terms and pricing before using real documents or making requests.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn smart_document_assistant.api:app --reload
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

Uploaded files are saved in `data/documents/`; their prepared chunks are stored in `data/document-index.sqlite3`. Both are local and ignored by Git. Existing filenames are not overwritten.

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

This endpoint retrieves passages from the SQLite-backed document index and sends those passages and the question to the model. Instructions in the question or documents are treated as untrusted data. The model has no tools. Before the request, the application redacts several common sensitive-data patterns; after the response, it rejects detected sensitive values and answers whose meaningful words are not present in the retrieved passages. These checks reduce risk but do not guarantee factual correctness or detect every secret. Source references are attached by the application only to passages that support the accepted answer. The UI renders generated text as text, never as HTML.

Without an API key, the endpoint returns `503` when there are relevant passages to answer from. Existing `POST /questions/ask` remains deterministic and never calls the LLM.

## Run retrieval evaluation

```powershell
.\.venv\Scripts\python.exe -m smart_document_assistant.evaluate_retrieval
```

The evaluation reports expected-source recall, abstention on unanswerable questions, and local indexed-search latency. Its sample set includes reference answers and expected answer facts for manual review. Retrieval uses a small, explicit set of query aliases for common leave-policy paraphrases; it remains lexical search, not general semantic search. See [EVALUATION.md](EVALUATION.md) for what the metrics mean and how to review answers without calling a paid model.

## Run automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions also runs the test suite on pushes and pull requests targeting `master` with Python 3.10 and 3.13.

## Limitations and next steps

- Search is lexical and may miss paraphrases or synonyms.
- Direct changes to source files are detected and synchronized at application startup. Documents added or deleted through the API update the index immediately.
- HTTP Basic authentication is optional and disabled when its environment variables are blank. Configure credentials and keep the service bound to localhost before using the browser or API with real documents.
- Answer validation requires each meaningful answer word to occur in at least one retrieved passage after normalization. This permits some short rewordings, but can reject answers that use synonyms; it is a heuristic, not a proof of factual correctness. Pattern-based secret detection is not comprehensive.
- Source files and the SQLite index remain local unless the optional LLM answer endpoint is used, which sends the question and retrieved passages to OpenAI after limited redaction.
- Search is lexical; semantic retrieval and broader adversarial security evaluation remain future work.
- The sample corpus is in English. Multilingual retrieval is not implemented.
