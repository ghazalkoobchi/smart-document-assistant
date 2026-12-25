from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from smart_document_assistant.api import create_app
from smart_document_assistant.config import Settings
from smart_document_assistant.llm import (
    LLMAuthenticationError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(tmp_path / "documents")
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_optional_basic_auth_protects_api_routes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("API_BASIC_USERNAME", "local-user")
    monkeypatch.setenv("API_BASIC_PASSWORD", "local-password")
    client = TestClient(create_app(tmp_path / "documents"))

    assert client.get("/health").status_code == 401
    assert client.get(
        "/health", auth=("local-user", "wrong-password")
    ).status_code == 401
    response = client.get("/health", auth=("local-user", "local-password"))

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_contains_valid_document_and_question_examples(
    client: TestClient,
) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]

    document_example = schemas["DocumentIngestRequest"]["examples"][0]
    question_example = schemas["QuestionRequest"]["examples"][0]
    assert document_example["filename"].endswith((".md", ".txt"))
    assert question_example["question"]


def test_ingest_list_and_question_flow(client: TestClient) -> None:
    ingest_response = client.post(
        "/documents/ingest",
        json={
            "filename": "hotel-rules.md",
            "content": "Guests must check out by 11:00 AM.",
        },
    )

    assert ingest_response.status_code == 201
    document_id = ingest_response.json()["document_id"]

    list_response = client.get("/documents")
    assert list_response.status_code == 200
    assert list_response.json() == [
        {
            "document_id": document_id,
            "filename": "hotel-rules.md",
            "size_bytes": len("Guests must check out by 11:00 AM."),
        }
    ]

    question_response = client.post(
        "/questions/ask",
        json={"question": "When must guests check out?", "top_k": 2},
    )
    payload = question_response.json()

    assert question_response.status_code == 200
    assert payload["has_matches"] is True
    assert payload["matches"][0]["source"] == "hotel-rules.md"
    assert payload["matches"][0]["document_id"] == document_id
    assert payload["matches"][0]["chunk_id"]
    assert "11:00 AM" in payload["matches"][0]["text"]


def test_upload_xlsx_document_and_search_its_cell_values(client: TestClient) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Leave policy"
    sheet.append(["Employee", "Annual leave days"])
    sheet.append(["Ava", 25])
    content = BytesIO()
    workbook.save(content)
    workbook.close()

    upload_response = client.post(
        "/documents/upload",
        files={
            "file": (
                "leave-summary.xlsx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert upload_response.status_code == 201
    assert upload_response.json()["filename"] == "leave-summary.xlsx"
    question_response = client.post(
        "/questions/ask",
        json={"question": "How many annual leave days are available?"},
    )

    assert question_response.status_code == 200
    matches = question_response.json()["matches"]
    assert matches
    assert matches[0]["source"] == "leave-summary.xlsx"
    assert "25" in matches[0]["text"]


def test_ingested_document_remains_searchable_after_app_restart(
    tmp_path: Path,
) -> None:
    documents_directory = tmp_path / "documents"
    first_client = TestClient(create_app(documents_directory))
    ingest_response = first_client.post(
        "/documents/ingest",
        json={
            "filename": "hotel-rules.md",
            "content": "Guests must check out by 11:00 AM.",
        },
    )
    assert ingest_response.status_code == 201

    restarted_client = TestClient(create_app(documents_directory))
    response = restarted_client.post(
        "/questions/ask",
        json={"question": "When must guests check out?"},
    )

    assert response.status_code == 200
    assert response.json()["matches"][0]["source"] == "hotel-rules.md"


@pytest.mark.parametrize(
    "filename",
    ["../outside.md", "folder\\outside.txt", "notes.csv"],
)
def test_ingest_rejects_unsafe_or_unsupported_filename(
    client: TestClient,
    filename: str,
) -> None:
    response = client.post(
        "/documents/ingest",
        json={"filename": filename, "content": "some content"},
    )

    assert response.status_code == 422


def test_ingest_rejects_empty_content(client: TestClient) -> None:
    response = client.post(
        "/documents/ingest",
        json={"filename": "empty.txt", "content": "  \n"},
    )

    assert response.status_code == 422


def test_ingest_does_not_overwrite_existing_document(client: TestClient) -> None:
    payload = {"filename": "policy.txt", "content": "First version."}
    assert client.post("/documents/ingest", json=payload).status_code == 201

    duplicate_response = client.post(
        "/documents/ingest",
        json={"filename": "policy.txt", "content": "Replacement."},
    )

    assert duplicate_response.status_code == 409
    assert (client.app.state.documents_directory / "policy.txt").read_text(
        encoding="utf-8"
    ) == "First version."


def test_question_validation_and_no_match_response(client: TestClient) -> None:
    blank_response = client.post("/questions/ask", json={"question": "   "})
    assert blank_response.status_code == 422

    no_match_response = client.post(
        "/questions/ask",
        json={"question": "What is the headquarters address?"},
    )
    assert no_match_response.status_code == 200
    assert no_match_response.json() == {
        "question": "What is the headquarters address?",
        "has_matches": False,
        "matches": [],
    }


def test_delete_document_by_id(client: TestClient) -> None:
    ingest_response = client.post(
        "/documents/ingest",
        json={"filename": "policy.md", "content": "Employees receive annual leave."},
    )
    document_id = ingest_response.json()["document_id"]

    delete_response = client.delete(f"/documents/{document_id}")

    assert delete_response.status_code == 200
    assert delete_response.json() == {
        "document_id": document_id,
        "filename": "policy.md",
        "status": "deleted",
    }
    assert client.get("/documents").json() == []
    search_response = client.post(
        "/questions/ask",
        json={"question": "How many annual leave days are available?"},
    )
    assert search_response.json()["has_matches"] is False


def test_delete_unknown_document_returns_404(client: TestClient) -> None:
    response = client.delete("/documents/not-a-document")

    assert response.status_code == 404


def test_answer_endpoint_returns_answer_and_application_sources(
    tmp_path: Path,
) -> None:
    class FakeAnswerGenerator:
        def generate(self, question: str, passages: list) -> str:
            assert question == "When is check-out?"
            assert passages
            return "Guests must check out by 11:00 AM."

    app = create_app(tmp_path / "documents", answer_generator=FakeAnswerGenerator())
    client = TestClient(app)
    client.post(
        "/documents/ingest",
        json={
            "filename": "hotel-rules.md",
            "content": "Guests must check out by 11:00 AM.",
        },
    )

    response = client.post(
        "/questions/answer",
        json={"question": "When is check-out?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Guests must check out by 11:00 AM."
    assert payload["sources"][0]["source"] == "hotel-rules.md"
    assert payload["sources"][0]["chunk_id"]


def test_answer_endpoint_returns_insufficient_evidence_without_calling_llm(
    tmp_path: Path,
) -> None:
    app = create_app(tmp_path / "empty-documents", answer_generator=None)
    client = TestClient(app)

    response = client.post(
        "/questions/answer",
        json={"question": "What time is check-out?"},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert "could not find" in response.json()["answer"].lower()


def test_answer_endpoint_requires_provider_when_relevant_context_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "smart_document_assistant.api.load_settings",
        lambda: Settings(
            openai_api_key=None,
            openai_model="gpt-6.3-astra",
            openai_timeout_seconds=30,
        ),
    )
    app = create_app(tmp_path / "documents")
    client = TestClient(app)
    client.post(
        "/documents/ingest",
        json={
            "filename": "hotel-rules.md",
            "content": "Guests must check out by 11:00 AM.",
        },
    )

    response = client.post(
        "/questions/answer",
        json={"question": "When must guests check out?"},
    )

    assert response.status_code == 503
    assert "disabled" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("provider_error", "expected_status"),
    [
        (LLMAuthenticationError("invalid key"), 503),
        (LLMRateLimitError("limited"), 503),
        (LLMTimeoutError("timed out"), 504),
        (LLMUnavailableError("offline"), 502),
        (LLMInvalidResponseError("bad response"), 502),
    ],
)
def test_answer_endpoint_maps_provider_failures_to_safe_http_errors(
    tmp_path: Path,
    provider_error: Exception,
    expected_status: int,
) -> None:
    class FailingAnswerGenerator:
        def generate(self, question: str, passages: list) -> str:
            raise provider_error

    app = create_app(
        tmp_path / "documents",
        answer_generator=FailingAnswerGenerator(),
    )
    client = TestClient(app)
    client.post(
        "/documents/ingest",
        json={
            "filename": "hotel-rules.md",
            "content": "Guests must check out by 11:00 AM.",
        },
    )

    response = client.post(
        "/questions/answer",
        json={"question": "When must guests check out?"},
    )

    assert response.status_code == expected_status
    assert "detail" in response.json()
