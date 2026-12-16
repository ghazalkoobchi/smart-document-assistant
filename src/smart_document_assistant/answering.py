"""Application service for grounded question answering."""

from dataclasses import dataclass

from .document_reader import SearchResult
from .llm import AnswerGenerator, LLMConfigurationError
from .security import contains_sensitive_data, is_answer_supported_by_passages

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find relevant information in the available documents."
)


@dataclass(frozen=True)
class SourceReference:
    """A source location attached by the application, not invented by the model."""

    document_id: str
    source: str
    chunk_id: str
    chunk_index: int


@dataclass(frozen=True)
class AnswerResult:
    """Generated answer and the exact passages provided to the model."""

    answer: str
    sources: list[SourceReference]


def answer_question(
    question: str,
    passages: list[SearchResult],
    generator: AnswerGenerator | None,
) -> AnswerResult:
    """Generate only when retrieval produced evidence, and attach its citations."""
    if not passages:
        return AnswerResult(answer=INSUFFICIENT_EVIDENCE_ANSWER, sources=[])

    if generator is None:
        raise LLMConfigurationError("No answer generator is configured")

    answer = generator.generate(question, passages)
    if contains_sensitive_data(answer) or not is_answer_supported_by_passages(
        answer, passages
    ):
        return AnswerResult(answer=INSUFFICIENT_EVIDENCE_ANSWER, sources=[])

    supporting_passages = [
        passage
        for passage in passages
        if is_answer_supported_by_passages(answer, [passage])
    ]
    sources = [
        SourceReference(
            document_id=passage.document_id,
            source=passage.source,
            chunk_id=passage.chunk_id,
            chunk_index=passage.chunk_index,
        )
        for passage in supporting_passages
    ]
    return AnswerResult(answer=answer, sources=sources)
