from smart_document_assistant.answering import answer_question
from smart_document_assistant.document_reader import SearchResult


def make_passage() -> SearchResult:
    return SearchResult(
        score=3,
        document_id="doc-123",
        source="hotel-rules.md",
        chunk_id="chunk-456",
        chunk_index=1,
        text="Guests must check out by 11:00 AM.",
    )


def test_no_passages_returns_safe_answer_without_generator_call() -> None:
    result = answer_question("When is check-out?", [], generator=None)

    assert "could not find" in result.answer.lower()
    assert result.sources == []


def test_answer_uses_generator_and_attaches_application_owned_sources() -> None:
    class FakeAnswerGenerator:
        def generate(self, question: str, passages: list[SearchResult]) -> str:
            assert question == "When is check-out?"
            assert passages == [make_passage()]
            return "Check-out is at 11:00 AM."

    result = answer_question(
        "When is check-out?",
        [make_passage()],
        generator=FakeAnswerGenerator(),
    )

    assert result.answer == "Check-out is at 11:00 AM."
    assert result.sources[0].source == "hotel-rules.md"
    assert result.sources[0].chunk_id == "chunk-456"


def test_answer_with_information_missing_from_passages_is_rejected() -> None:
    class UnsupportedAnswerGenerator:
        def generate(self, question: str, passages: list[SearchResult]) -> str:
            return "Guests must check out by 9:00 AM."

    result = answer_question(
        "When is check-out?",
        [make_passage()],
        generator=UnsupportedAnswerGenerator(),
    )

    assert result.answer == (
        "I could not find relevant information in the available documents."
    )
    assert result.sources == []


def test_sensitive_value_is_not_returned_from_generated_answer() -> None:
    class LeakingAnswerGenerator:
        def generate(self, question: str, passages: list[SearchResult]) -> str:
            return "The API key is sk-123456789012345678901234."

    result = answer_question(
        "What is the API key?",
        [make_passage()],
        generator=LeakingAnswerGenerator(),
    )

    assert "sk-123456789012345678901234" not in result.answer
    assert result.sources == []
