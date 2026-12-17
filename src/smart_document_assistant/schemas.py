"""Pydantic request and response models for the REST API."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .document_reader import SUPPORTED_EXTENSIONS


class DocumentIngestRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "filename": "hotel-rules.md",
                    "content": "Guests must check out by 11:00 AM.",
                }
            ]
        }
    )

    filename: str = Field(min_length=1, max_length=255)
    content: str = Field(max_length=1_000_000)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        filename = value.strip()
        if (
            not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
        ):
            raise ValueError("filename must be a plain file name")

        if Path(filename).suffix.casefold() not in SUPPORTED_EXTENSIONS:
            raise ValueError("filename must end with .md or .txt")

        return filename

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("document content cannot be empty")
        return value


class QuestionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"question": "How many annual leave days are available?", "top_k": 3}
            ]
        }
    )

    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("question cannot be blank")
        return question


class HealthResponse(BaseModel):
    status: str


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    size_bytes: int


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    status: str


class DocumentDeleteResponse(BaseModel):
    document_id: str
    filename: str
    status: str


class PassageMatch(BaseModel):
    document_id: str
    source: str
    chunk_id: str
    chunk_index: int
    score: int
    semantic_score: float | None = None
    text: str


class QuestionResponse(BaseModel):
    question: str
    has_matches: bool
    matches: list[PassageMatch]


class SourceReferenceResponse(BaseModel):
    document_id: str
    source: str
    chunk_id: str
    chunk_index: int


class QuestionAnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReferenceResponse]
