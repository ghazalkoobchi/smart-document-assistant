# Smart Document Assistant

A small Python application that extracts and searches local Markdown, plain-text, PDF, Word, and Excel documents and exposes the results through a REST API.

## Current capabilities

- Reads UTF-8 `.md`, `.txt`, `.csv`, and `.tsv` files, text-based `.pdf` files, `.docx` files, and `.xls`/`.xlsx` workbooks from `data/documents/` in English, Spanish, and Persian.
- Detects comma or semicolon delimiters in CSV files and reads tab-delimited TSV files as text.
- Enforces a 1 MB upload limit and extracts PDF text layers, DOCX paragraphs/tables, and visible XLSX worksheet cells locally.
- Splits text into overlapping word-based chunks and retains stable document and chunk identifiers.
- Stores prepared document chunks in a local SQLite index and synchronizes it with source files at startup.
- Uses transparent lexical word-overlap scoring by default; optional modes add local semantic scoring.
- Offers opt-in hybrid or semantic retrieval with a multilingual local embedding model; keyword search remains the default and needs no model download.
- Exposes health, document ingestion, document listing, and question-search endpoints with FastAPI and Pydantic validation.
- Supports deleting an ingested document by its document ID.
- Can optionally generate document-grounded answers through the OpenAI Responses API.
- Includes an offline retrieval evaluation set and automated tests.

Keyword search remains available without an API key. Model answers are a separate, optional endpoint and include source references created by the application. The SQLite database stores derived chunks and identifiers; original documents remain local. Neither is committed to Git. PDF, DOCX, XLS, and XLSX extraction happens locally; CSV and TSV use Python's standard library. Scanned PDFs need OCR and are not supported.

## Architecture

The Python application lives in `src/smart_document_assistant/`. `api.py` handles HTTP requests. `document_reader.py` extracts text from supported local formats before chunking. `RAGService` coordinates the application flow: it asks `SQLiteDocumentIndex` for relevant chunks and, for answer requests, passes those chunks to an optional `AnswerGenerator`. `OpenAIResponsesGenerator` contains the provider-specific HTTP request. Retrieval and generation can be tested independently. Tests live in `tests/`, sample documents and evaluation data in `data/`, and browser assets beside the application package in `src/smart_document_assistant/static/`. See the [architecture and engineering decisions](docs/architecture.md) for the full data flow and trade-offs.

Keyword mode is the default. Text search normalizes Unicode, Persian Arabic-letter variants, Persian/Arabic digits, and Persian half-spaces before token matching. In hybrid or semantic mode, FastEmbed runs the selected ONNX embedding model locally and stores vectors in SQLite by chunk and model, then loads them into memory at startup; only missing vectors are generated again. API uploads and deletions update the active index immediately; direct file changes are synchronized when the app restarts. The database is stored at `data/document-index.sqlite3` and is ignored by Git. The first semantic-mode startup downloads the model unless it is already cached. The browser interface remains in English, while question fields and retrieved or generated text use automatic text direction for right-to-left content.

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

## Optional semantic retrieval

The existing lexical mode is unchanged unless you opt in. Semantic retrieval uses a local embedding model; it does not send documents or questions to an external embedding API. FastEmbed requires Python 3.11 or newer, while keyword mode still supports the project's Python 3.10 minimum. Install the optional dependency:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[semantic]"
```

Set `RETRIEVAL_MODE=hybrid` to combine lexical and semantic ranking, or `RETRIEVAL_MODE=semantic` to rank by semantic similarity alone. The default is `keyword`. `EMBEDDING_MODEL` defaults to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; `FASTEMBED_CACHE_PATH` can point to a local model cache. The model is downloaded on first use, so that first semantic-mode startup needs network access. The repository includes small English, Spanish, and Persian sample documents and an offline evaluation set for all three languages. Semantic-only retrieval uses a cosine cutoff of `0.58`, with a lower `0.48` cutoff for candidates that also meet the lexical relevance floor; hybrid retrieval admits semantic-only candidates at `0.58` and combines capped lexical overlap and cosine similarity equally. Hotel check-in/check-out contradictions are filtered across the three sample languages. These are development heuristics, not calibrated confidence values; review evaluation results before making quality claims.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn smart_document_assistant.api:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive OpenAPI documentation is at `http://127.0.0.1:8000/docs`.
The browser interface is at `http://127.0.0.1:8000/`.

## Use the browser interface

Open `http://127.0.0.1:8000/` after starting the API. Choose a `.md`, `.txt`, `.csv`, `.tsv`, `.pdf`, `.docx`, `.xls`, or `.xlsx` document (up to 1 MB) to add it, then use **Find passages** to search locally. PDF text is extracted from text layers; scanned pages do not work because OCR is not included. Excel uploads include visible worksheets and stored cell values; formulas are not executed or recalculated. CSV and TSV rows are parsed locally as text. **Generate grounded answer** is a separate action that sends retrieved text to OpenAI and may incur API usage charges. The interface displays matching passages, generated answers, source names, chunk IDs, and understandable errors. Document text is rendered as text rather than HTML.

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

This JSON endpoint remains for UTF-8 Markdown and text content. For browser uploads
and binary formats, use `POST /documents/upload` with `multipart/form-data` and a
`file` field. The upload endpoint accepts `.md`, `.txt`, `.csv`, `.tsv`, `.pdf`,
`.docx`, `.xls`, and `.xlsx` files up to 1 MB and extracts the text locally. Password-protected
PDFs and PDFs without an extractable text layer are rejected. Excel processing
skips hidden sheets and does not execute or recalculate formulas; XLSX may use
cached formula results saved in the workbook. Password-protected XLS workbooks
and macro-enabled `.xlsm` files are not supported.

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

The response contains matching passage text, scores, the source filename, and stable document/chunk identifiers. In keyword mode, `score` counts distinct non-stopword tokens shared with the question. Hybrid and semantic modes also return cosine `semantic_score`. Neither score is a probability or guarantee of correctness.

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

The evaluation reports expected-source recall, abstention on unanswerable questions, ranking metrics, and local indexed-search latency. It follows `RETRIEVAL_MODE`, so it can compare keyword, hybrid, or semantic retrieval over the same English, Spanish, and Persian samples. The corpus is deliberately small; treat results as a development check, not evidence of production-level or general multilingual quality. It includes reference answers and expected answer facts for manual review. See [EVALUATION.md](EVALUATION.md) for metric definitions and review guidance.

## Run automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

GitHub Actions also runs the test suite on pushes and pull requests targeting `master` with Python 3.10 and 3.13.

## Run offline security evaluation

```powershell
.\.venv\Scripts\python.exe -m smart_document_assistant.evaluate_security
```

This deterministic check exercises selected prompt-injection, redaction, unsupported-answer, citation, and provider-request safeguards without making a network request or calling OpenAI. It complements the automated tests; it is not a substitute for a broader red-team review.

## Limitations and next steps

- Semantic and hybrid modes use a general-purpose multilingual model. The evaluation corpus is small and cannot establish equal quality across languages or domains; similarity scores are not probabilities.
- PDF parsing extracts text layers only. OCR, legacy `.doc` files, and layout-faithful table reconstruction are not supported.
- Excel support includes `.xls` and `.xlsx`; macro-enabled `.xlsm` files are not supported. Formula cells are not executed or recalculated, so stored formula results may be missing or stale.
- Direct changes to source files are detected and synchronized at application startup. Documents added or deleted through the API update the index immediately.
- HTTP Basic authentication is optional and disabled when its environment variables are blank. Configure credentials and keep the service bound to localhost before using the browser or API with real documents.
- Answer validation requires each answer sentence's meaningful words to occur in one source sentence after normalization. This reduces unsupported combinations across sentences but can reject answers that use synonyms; it is a heuristic, not a proof of factual correctness. Pattern-based secret detection is not comprehensive.
- Source files and the SQLite index remain local unless the optional LLM answer endpoint is used, which sends the question and retrieved passages to OpenAI after limited redaction.
- Real OpenAI answer generation has not been verified with a live API key; generated Persian and Spanish answers remain unverified.
- The offline security evaluation covers a small set of explicit scenarios. It does not replace broader red-team testing or prove resistance to every prompt-injection or data-exfiltration attempt.
