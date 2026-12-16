"""In-memory and SQLite-backed lexical indexes for local document chunks."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3

from .document_reader import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MINIMUM_RELEVANCE_SCORE,
    SearchResult,
    chunk_id_for,
    document_id_for,
    expand_query_tokens,
    find_documents,
    load_document,
    score_chunk,
    split_into_chunks,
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

        question_tokens = expand_query_tokens(question)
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


class SQLiteDocumentIndex:
    """Persist prepared chunks locally while keeping source files on disk."""

    def __init__(
        self,
        documents_directory: Path,
        database_path: Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self._documents_directory = documents_directory
        self._database_path = database_path
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()
        self.rebuild()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _create_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    document_id TEXT NOT NULL REFERENCES documents(document_id)
                        ON DELETE CASCADE,
                    chunk_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (document_id, chunk_index)
                )
                """
            )

    def rebuild(self) -> None:
        """Sync the persistent chunks with the current local source files."""
        document_paths = find_documents(self._documents_directory)
        current_sources = {path.name.casefold() for path in document_paths}

        with self._connect() as connection:
            existing_sources = connection.execute(
                "SELECT source FROM documents"
            ).fetchall()
            for row in existing_sources:
                if row["source"].casefold() not in current_sources:
                    connection.execute(
                        "DELETE FROM documents WHERE source = ?", (row["source"],)
                    )

        for document_path in document_paths:
            self.index_document(document_path)

    def index_document(self, document_path: Path) -> None:
        """Save or refresh a document's chunk records in one transaction."""
        try:
            content = load_document(document_path)
        except FileNotFoundError:
            self.remove_document(document_id_for(document_path))
            return

        document_id = document_id_for(document_path)
        content_hash = sha256(content.encode("utf-8")).hexdigest()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT content_hash FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if existing is not None and existing["content_hash"] == content_hash:
                return

            connection.execute(
                """
                INSERT INTO documents (document_id, source, content_hash)
                VALUES (?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source = excluded.source,
                    content_hash = excluded.content_hash
                """,
                (document_id, document_path.name, content_hash),
            )
            connection.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document_id,)
            )
            chunks = split_into_chunks(content, self._chunk_size, self._overlap)
            connection.executemany(
                """
                INSERT INTO chunks (document_id, chunk_id, chunk_index, text)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        chunk_id_for(document_id, chunk_index, text),
                        chunk_index,
                        text,
                    )
                    for chunk_index, text in enumerate(chunks, start=1)
                ],
            )

    def remove_document(self, document_id: str) -> None:
        """Delete a document record and its chunks from the local database."""
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM documents WHERE document_id = ?", (document_id,)
            )

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Rank persisted chunks with the same deterministic lexical scoring."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")

        question_tokens = expand_query_tokens(question)
        if not question_tokens:
            return []

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT documents.document_id, documents.source,
                       chunks.chunk_id, chunks.chunk_index, chunks.text
                FROM chunks
                JOIN documents ON documents.document_id = chunks.document_id
                """
            ).fetchall()

        results: list[SearchResult] = []
        for row in rows:
            score = score_chunk(question_tokens, row["text"])
            if score < MINIMUM_RELEVANCE_SCORE:
                continue
            results.append(
                SearchResult(
                    score=score,
                    document_id=row["document_id"],
                    source=row["source"],
                    chunk_id=row["chunk_id"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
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
