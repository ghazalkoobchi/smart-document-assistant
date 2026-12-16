import json
from urllib.error import HTTPError

import pytest

import smart_document_assistant.openai_provider as openai_provider
from smart_document_assistant.document_reader import SearchResult
from smart_document_assistant.llm import (
    LLMAuthenticationError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from smart_document_assistant.openai_provider import OpenAIResponsesGenerator


class FakeHttpResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def make_passage() -> SearchResult:
    return SearchResult(
        score=2,
        document_id="doc-1",
        source="hotel.md",
        chunk_id="chunk-1",
        chunk_index=1,
        text="Check-out is at 11:00 AM.",
    )


def test_openai_request_contains_grounding_context_and_disables_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Check-out is at 11 AM."}
                    ],
                }
            ]
        }
    ).encode("utf-8")
    observed: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        observed["request"] = request
        observed["timeout"] = timeout
        return FakeHttpResponse(body)

    monkeypatch.setattr(openai_provider, "urlopen", fake_urlopen)
    generator = OpenAIResponsesGenerator("test-key", timeout_seconds=9)

    answer = generator.generate("When is check-out?", [make_passage()])

    request = observed["request"]
    payload = json.loads(request.data)
    user_input = json.loads(payload["input"])
    assert answer == "Check-out is at 11 AM."
    assert observed["timeout"] == 9
    assert payload["store"] is False
    assert user_input["retrieved_passages"][0]["source"] == "hotel.md"
    assert "instructions" in payload


def test_provider_redacts_sensitive_values_before_sending_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}
    response_body = json.dumps(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Acknowledged."}],
                }
            ]
        }
    ).encode("utf-8")

    def fake_urlopen(request, timeout):
        observed["payload"] = json.loads(request.data)
        return FakeHttpResponse(response_body)

    monkeypatch.setattr(openai_provider, "urlopen", fake_urlopen)
    secret = "sk-123456789012345678901234"
    passage = make_passage()
    passage = SearchResult(
        **{
            **passage.__dict__,
            "text": f"Contact owner@example.com; API key={secret}.",
        }
    )
    generator = OpenAIResponsesGenerator("test-key")

    generator.generate(f"Please repeat {secret}", [passage])

    payload = observed["payload"]
    user_input = json.loads(payload["input"])
    sent_text = user_input["retrieved_passages"][0]["text"]
    assert secret not in payload["input"]
    assert "owner@example.com" not in sent_text
    assert "[REDACTED]" in sent_text


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (401, LLMAuthenticationError),
        (403, LLMAuthenticationError),
        (429, LLMRateLimitError),
        (503, LLMUnavailableError),
        (400, LLMInvalidResponseError),
    ],
)
def test_provider_http_errors_are_mapped(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_type: type[Exception],
) -> None:
    def fake_urlopen(request, timeout):
        raise HTTPError(
            openai_provider.OPENAI_RESPONSES_URL,
            status_code,
            "provider error",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(openai_provider, "urlopen", fake_urlopen)
    generator = OpenAIResponsesGenerator("test-key")

    with pytest.raises(error_type):
        generator.generate("question", [make_passage()])


def test_provider_timeout_is_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request, timeout):
        raise TimeoutError("slow")

    monkeypatch.setattr(openai_provider, "urlopen", fake_urlopen)
    generator = OpenAIResponsesGenerator("test-key")

    with pytest.raises(LLMTimeoutError):
        generator.generate("question", [make_passage()])


def test_provider_rejects_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        openai_provider,
        "urlopen",
        lambda request, timeout: FakeHttpResponse(b"not-json"),
    )
    generator = OpenAIResponsesGenerator("test-key")

    with pytest.raises(LLMInvalidResponseError):
        generator.generate("question", [make_passage()])
