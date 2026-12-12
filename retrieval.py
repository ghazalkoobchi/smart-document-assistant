"""In-memory lexical index for chunks from local documents."""

from dataclasses import dataclass
from pathlib import Path

from document_reader import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MINIMUM_RELEVANCE_SCORE,
    SearchResult,
    chunk_id_for,
    document_id_for,
    find_documents,
    load_document,
    score_chunk,
    split_into_chunks,
    tokenize,
)


@dataclass(frozen=True)
class IndexedPassage:
    """A prepared chunk stored in the in-memory search index."""

    document_id: str
    source: str
    chunk_id: str
    chunk_index: int
    text: str


class InMemoryDocumentIndex:
    """Index local document chunks for fast repeated lexical searches."""

    def __init__(
        self,
        documents_directory: Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self._documents_directory = documents_directory
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._passages: list[IndexedPassage] = []
        self.rebuild()

    def rebuild(self) -> None:
        """Discard the current index and rebuild it from supported files."""
        self._passages.clear()
        for document_path in find_documents(self._documents_directory):
            self.index_document(document_path)

    def index_document(self, document_path: Path) -> None:
        """Replace this document's chunks in the index with its current content."""
        document_id = document_id_for(document_path)
        self.remove_document(document_id)

        try:
            content = load_document(document_path)
        except FileNotFoundError:
            return

        for chunk_index, text in enumerate(
            split_into_chunks(content, self._chunk_size, self._overlap),
            start=1,
        ):
            self._passages.append(
                IndexedPassage(
                    document_id=document_id,
                    source=document_path.name,
                    chunk_id=chunk_id_for(document_id, chunk_index, text),
                    chunk_index=chunk_index,
                    text=text,
                )
            )

    def remove_document(self, document_id: str) -> None:
        """Remove all indexed chunks belonging to a document ID."""
        self._passages = [
            passage
            for passage in self._passages
            if passage.document_id != document_id
        ]

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Return the best indexed passages for a question."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")

        question_tokens = tokenize(question)
        if not question_tokens:
            return []

        results: list[SearchResult] = []
        for passage in self._passages:
            score = score_chunk(question_tokens, passage.text)
            if score < MINIMUM_RELEVANCE_SCORE:
                continue

            results.append(
                SearchResult(
                    score=score,
                    document_id=passage.document_id,
                    source=passage.source,
                    chunk_id=passage.chunk_id,
                    chunk_index=passage.chunk_index,
                    text=passage.text,
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                result.source.casefold(),
                result.chunk_index,
            )
        )
        return results[:top_k]
