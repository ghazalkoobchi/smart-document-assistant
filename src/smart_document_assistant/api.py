"""FastAPI application exposing local document search over HTTP."""

import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles

from .config import load_settings
from .document_reader import (
    MAX_DOCUMENT_BYTES,
    SUPPORTED_EXTENSIONS,
    document_id_for,
    extract_document_text,
    find_documents,
)
from .embeddings import LocalTextEmbedder
from .llm import (
    AnswerGenerator,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from .openai_provider import OpenAIResponsesGenerator
from .rag_service import RAGService
from .retrieval import SQLiteDocumentIndex
from .schemas import (
    DocumentIngestRequest,
    DocumentDeleteResponse,
    DocumentSummary,
    HealthResponse,
    IngestResponse,
    PassageMatch,
    QuestionAnswerResponse,
    QuestionRequest,
    QuestionResponse,
    SourceReferenceResponse,
)

PACKAGE_DIRECTORY = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIRECTORY.parents[1]
DEFAULT_DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"
STATIC_DIRECTORY = PACKAGE_DIRECTORY / "static"


def create_app(
    documents_directory: Path = DEFAULT_DOCUMENTS_DIRECTORY,
    answer_generator: AnswerGenerator | None = None,
    index_database_path: Path | None = None,
) -> FastAPI:
    """Create the API app, allowing tests to supply an isolated data directory."""
    settings = load_settings()
    dependencies = []
    if settings.api_basic_username and settings.api_basic_password:
        basic_auth = HTTPBasic(auto_error=False)

        def require_basic_auth(
            credentials: HTTPBasicCredentials | None = Depends(basic_auth),
        ) -> None:
            username_matches = bool(
                credentials
                and secrets.compare_digest(
                    credentials.username, settings.api_basic_username or ""
                )
            )
            password_matches = bool(
                credentials
                and secrets.compare_digest(
                    credentials.password, settings.api_basic_password or ""
                )
            )
            if not (username_matches and password_matches):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required.",
                    headers={"WWW-Authenticate": "Basic"},
                )

        dependencies.append(Depends(require_basic_auth))

    app = FastAPI(
        title="Smart Document Assistant API",
        description=(
            "Ingest local Markdown, text, CSV, TSV, PDF, DOCX, XLS, and XLSX documents; retrieve "
            "relevant passages; and optionally generate grounded answers."
        ),
        version="0.1.0",
        dependencies=dependencies,
    )

    app.state.documents_directory = documents_directory.resolve()
    if index_database_path is None:
        index_database_path = (
            app.state.documents_directory.parent / "document-index.sqlite3"
        )
    app.state.index_database_path = index_database_path.resolve()

    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIRECTORY),
        name="static",
    )

    embedder = (
        LocalTextEmbedder(settings.embedding_model)
        if settings.retrieval_mode != "keyword"
        else None
    )
    document_index = SQLiteDocumentIndex(
        app.state.documents_directory,
        app.state.index_database_path,
        embedder=embedder,
        retrieval_mode=settings.retrieval_mode,
    )

    if answer_generator is None:
        if settings.openai_api_key:
            answer_generator = OpenAIResponsesGenerator(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                timeout_seconds=settings.openai_timeout_seconds,
            )
    app.state.answer_generator = answer_generator
    app.state.rag_service = RAGService(document_index, answer_generator)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html")

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post(
        "/documents/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def ingest_document(request: DocumentIngestRequest) -> IngestResponse:
        directory = app.state.documents_directory
        try:
            directory.mkdir(parents=True, exist_ok=True)
            document_path = directory / request.filename
            with document_path.open("x", encoding="utf-8") as file:
                file.write(request.content)
        except FileExistsError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A document with this filename already exists.",
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The document could not be saved.",
            ) from exc

        app.state.rag_service.index_document(document_path)

        return IngestResponse(
            document_id=document_id_for(document_path),
            filename=document_path.name,
            status="ingested",
        )

    @app.post(
        "/documents/upload",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def upload_document(file: UploadFile = File(...)) -> IngestResponse:
        filename = file.filename or ""
        if (
            not filename
            or len(filename) > 255
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Upload a file with a plain filename.",
            )
        if Path(filename).suffix.casefold() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Supported files: .md, .txt, .csv, .tsv, .pdf, .docx, .xls, and .xlsx.",
            )

        content = file.file.read(MAX_DOCUMENT_BYTES + 1)
        if len(content) > MAX_DOCUMENT_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Documents must be no larger than 1 MB.",
            )
        try:
            extracted_text = extract_document_text(filename, content)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Document parsing dependencies are missing. "
                    "Reinstall the project dependencies."
                ),
            ) from exc
        if not extracted_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document content cannot be empty.",
            )

        directory = app.state.documents_directory
        try:
            directory.mkdir(parents=True, exist_ok=True)
            document_path = directory / filename
            with document_path.open("xb") as saved_file:
                saved_file.write(content)
        except FileExistsError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A document with this filename already exists.",
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The document could not be saved.",
            ) from exc

        app.state.rag_service.index_document(document_path)
        return IngestResponse(
            document_id=document_id_for(document_path),
            filename=document_path.name,
            status="ingested",
        )

    @app.get(
        "/documents",
        response_model=list[DocumentSummary],
        tags=["documents"],
    )
    def list_documents() -> list[DocumentSummary]:
        document_paths = find_documents(app.state.documents_directory)
        return [
            DocumentSummary(
                document_id=document_id_for(path),
                filename=path.name,
                size_bytes=path.stat().st_size,
            )
            for path in document_paths
        ]

    @app.delete(
        "/documents/{document_id}",
        response_model=DocumentDeleteResponse,
        tags=["documents"],
    )
    def delete_document(document_id: str) -> DocumentDeleteResponse:
        document_paths = find_documents(app.state.documents_directory)
        document_path = next(
            (path for path in document_paths if document_id_for(path) == document_id),
            None,
        )
        if document_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        try:
            document_path.unlink()
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The document could not be deleted.",
            ) from exc

        app.state.rag_service.remove_document(document_id)

        return DocumentDeleteResponse(
            document_id=document_id,
            filename=document_path.name,
            status="deleted",
        )

    @app.post(
        "/questions/ask",
        response_model=QuestionResponse,
        tags=["questions"],
    )
    def ask_question(request: QuestionRequest) -> QuestionResponse:
        results = app.state.rag_service.retrieve(
            question=request.question,
            top_k=request.top_k,
        )
        matches = [
            PassageMatch(
                document_id=result.document_id,
                source=result.source,
                chunk_id=result.chunk_id,
                chunk_index=result.chunk_index,
                score=result.score,
                semantic_score=result.semantic_score,
                text=result.text,
            )
            for result in results
        ]
        return QuestionResponse(
            question=request.question,
            has_matches=bool(matches),
            matches=matches,
        )

    @app.post(
        "/questions/answer",
        response_model=QuestionAnswerResponse,
        tags=["questions"],
    )
    def answer_user_question(request: QuestionRequest) -> QuestionAnswerResponse:
        try:
            result = app.state.rag_service.answer(
                question=request.question,
                top_k=request.top_k,
            )
        except LLMConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM answers are disabled. Configure OPENAI_API_KEY to enable them.",
            ) from exc
        except LLMAuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The AI provider authentication failed. Check server configuration.",
            ) from exc
        except LLMRateLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The AI provider is temporarily rate-limiting requests.",
            ) from exc
        except LLMTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="The AI provider did not respond before the timeout.",
            ) from exc
        except LLMUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="The AI provider is temporarily unavailable.",
            ) from exc
        except LLMInvalidResponseError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="The AI provider returned an invalid response.",
            ) from exc

        return QuestionAnswerResponse(
            question=request.question,
            answer=result.answer,
            sources=[
                SourceReferenceResponse(
                    document_id=source.document_id,
                    source=source.source,
                    chunk_id=source.chunk_id,
                    chunk_index=source.chunk_index,
                )
                for source in result.sources
            ],
        )

    return app


app = create_app()
