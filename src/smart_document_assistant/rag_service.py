"""RAG orchestration that keeps retrieval and generation independently testable."""

from pathlib import Path
from typing import Protocol

from .answering import AnswerResult, answer_question
from .document_reader import SearchResult
from .llm import AnswerGenerator


class DocumentIndex(Protocol):
    """Operations the RAG service needs from a document index."""

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]: ...

    def index_document(self, document_path: Path) -> None: ...

    def remove_document(self, document_id: str) -> None: ...


class RAGService:
    """Connect retrieval to optional answer generation and source attribution."""

    def __init__(
        self,
        document_index: DocumentIndex,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        self._document_index = document_index
        self._answer_generator = answer_generator

    def retrieve(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Find relevant indexed passages without making an LLM request."""
        return self._document_index.search(question, top_k=top_k)

    def answer(self, question: str, top_k: int = 3) -> AnswerResult:
        """Retrieve first, then generate from those passages and attach their sources."""
        passages = self.retrieve(question, top_k=top_k)
        return answer_question(question, passages, self._answer_generator)

    def index_document(self, document_path: Path) -> None:
        """Add or refresh one document after API ingestion."""
        self._document_index.index_document(document_path)

    def remove_document(self, document_id: str) -> None:
        """Remove one document's chunks after API deletion."""
        self._document_index.remove_document(document_id)
