from pathlib import Path

from smart_document_assistant.rag_service import RAGService
from smart_document_assistant.retrieval import InMemoryDocumentIndex


def test_rag_service_retrieves_then_generates_with_passages(
    tmp_path: Path,
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "hotel-rules.md").write_text(
        "Guests must check out by 11:00 AM.",
        encoding="utf-8",
    )

    class FakeAnswerGenerator:
        def generate(self, question: str, passages: list) -> str:
            assert question == "When must guests check out?"
            assert passages
            assert passages[0].source == "hotel-rules.md"
            return "Guests must check out by 11:00 AM."

    service = RAGService(
        InMemoryDocumentIndex(documents),
        answer_generator=FakeAnswerGenerator(),
    )
    result = service.answer("When must guests check out?")

    assert result.answer == "Guests must check out by 11:00 AM."
    assert result.sources[0].source == "hotel-rules.md"
    assert result.sources[0].chunk_index == 1


def test_rag_service_does_not_call_generator_without_retrieved_evidence(
    tmp_path: Path,
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()

    class FailingAnswerGenerator:
        def generate(self, question: str, passages: list) -> str:
            raise AssertionError("Generator should not run without evidence")

    service = RAGService(
        InMemoryDocumentIndex(documents),
        answer_generator=FailingAnswerGenerator(),
    )
    result = service.answer("What is the headquarters address?")

    assert result.sources == []
    assert "could not find" in result.answer.lower()
