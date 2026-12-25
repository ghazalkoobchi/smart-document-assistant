# Architecture and engineering decisions

## System overview

The app is a local document search service. FastAPI serves both the browser UI
and the API. Document parsing and retrieval run locally; calling the optional
answer endpoint is the only path that sends question text and retrieved passages
to an external model provider.

```mermaid
flowchart LR
    Browser[Browser UI] --> API[FastAPI]
    Files[Uploaded or local files] --> Reader[Document readers]
    API --> Reader
    Reader --> Chunks[Normalized text chunks]
    Chunks --> Index[SQLite document index]
    Index --> Search[Keyword, hybrid, or semantic retrieval]
    API --> Search
    Search --> Results[Passages and source metadata]
    Results --> UI[Search results]
    Results -->|Optional answer request| Guard[Redaction and provider request]
    Guard --> Provider[OpenAI Responses API]
    Provider --> Validation[Answer support and sensitive-data checks]
    Validation --> UI
```

## Request and indexing paths

### Add a document

`POST /documents/upload` checks the filename, extension, and 1 MB upload limit.
The parser extracts text from Markdown, UTF-8 text, CSV, TSV, PDF text layers,
DOCX, XLS, or XLSX. Archive-based formats are checked for bounded expansion;
spreadsheet readers skip hidden worksheets and do not execute macros or
recalculate formulas. Scanned PDFs, password-protected workbooks, and XLSM are
not supported.

The original file is saved under `data/documents/`. Extracted text is split into
overlapping word-based chunks, which are written to `data/document-index.sqlite3`.
The index is rebuilt or synchronized when source files change at startup; API
uploads and deletions update it immediately. Stored chunks and originals are
local files and are excluded from Git.

### Retrieve passages

`POST /questions/ask` searches the local index and returns passage text, scores,
and source identifiers. Keyword search is the default. It normalizes Unicode,
Persian letter variants, and digits before scoring token overlap. Optional
semantic and hybrid modes use a multilingual embedding model through FastEmbed;
embeddings are generated locally and stored with the indexed chunks. The first
use may need to download the model. Similarity and hybrid scores are ranking
signals, not calibrated confidence values.

### Generate an answer

`POST /questions/answer` first retrieves passages. If none are found, the app
returns its insufficient-evidence response without calling a model. Otherwise,
the provider adapter sends the question and retrieved passages to the OpenAI
Responses API. It sets `store: false`, supplies no tools, and redacts selected
credential and personal-data patterns before sending.

The provider prompt treats questions and document text as untrusted data. After
the response, the app rejects detected sensitive values and requires each answer
sentence's meaningful words to be present in one source sentence. Citations are
assembled from application-owned passage metadata, not model-generated source
names. This is a conservative lexical check: it can reject some valid paraphrases
and cannot prove semantic entailment.

## API surface

| Route | Purpose |
| --- | --- |
| `GET /` | Serve the browser interface |
| `GET /health` | Report process health |
| `POST /documents/ingest` | Save UTF-8 Markdown or text supplied as JSON |
| `POST /documents/upload` | Parse and index a supported uploaded file |
| `GET /documents` | List indexed source files |
| `DELETE /documents/{document_id}` | Remove a source file and its indexed chunks |
| `POST /questions/ask` | Return matching passages without an LLM call |
| `POST /questions/answer` | Optionally request a grounded model answer |

Basic authentication is optional and disabled when credentials are empty. The
service is intended for local use unless authentication and transport protection
are configured for the deployment environment.

## Design choices

- **Local-first retrieval:** the default keyword mode works without a model
  download, API key, or external vector database. This keeps local runs simple
  and makes the retrieval path easy to inspect.
- **SQLite index:** chunks and optional embeddings share a small persistent index
  that is straightforward to reset and rebuild from the local source files.
- **Optional generation:** retrieval remains useful without an OpenAI key. The
  separate answer endpoint makes provider cost and data transfer explicit.
- **Bounded parsers:** supported formats have upload or extraction limits so a
  document cannot cause unbounded indexing work.
- **Explicit evaluation:** retrieval quality and selected security behaviors are
  measured offline; see [EVALUATION.md](../EVALUATION.md). The corpus is a
  development sample, not a production benchmark.
