"""In-memory and SQLite-backed lexical or local semantic indexes."""

import logging
import re
import sqlite3
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Protocol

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
    normalize_text,
    score_chunk,
    split_into_chunks,
)

MINIMUM_SEMANTIC_SCORE = 0.58
MINIMUM_SEMANTIC_WITH_LEXICAL_SUPPORT = 0.48
MINIMUM_HYBRID_SEMANTIC_SCORE = 0.58
logger = logging.getLogger(__name__)
_STAY_ACTION_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "checkin": tuple(
        re.compile(pattern)
        for pattern in (
            r"\bcheck (?:in|into)\b",
            r"\b(?:registrarse|registro de entrada|entrada al hotel)\b",
            r"(?:ورود|وارد شدن).{0,30}(?:هتل|اتاق)",
            r"(?:هتل|اتاق).{0,30}ورود",
        )
    ),
    "checkout": tuple(
        re.compile(pattern)
        for pattern in (
            r"\bcheck out\b",
            r"\b(?:salir|salida|abandonar).{0,40}(?:hotel|habitacion)\b",
            r"\b(?:hotel|habitacion).{0,40}(?:salir|salida|abandonar)\b",
            r"\b(?:guests?|visitors?|travelers?).{0,40}(?:leave|depart)\b",
            r"\b(?:leave|depart).{0,40}(?:hotel|room)\b",
            r"(?:تحویل|تخلیه|ترک|خروج).{0,30}(?:اتاق|هتل)",
            r"(?:اتاق|هتل).{0,50}(?:تحویل|تخلیه|ترک|خروج)",
        )
    ),
}


class TextEmbedder(Protocol):
    """Minimal interface for an optional local embedding model."""

    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _serialize_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _deserialize_vector(value: bytes) -> list[float]:
    if len(value) % 4:
        raise ValueError("Stored embedding has an invalid byte length")
    dimensions = len(value) // 4
    return list(struct.unpack(f"<{dimensions}f", value))


def _checkin_checkout_conflict(question: str, passage: str) -> bool:
    """Reject passages about hotel arrival when asked about departure, or vice versa."""

    def stay_action(text: str) -> str | None:
        normalized = re.sub(r"[-\s]+", " ", normalize_text(text))
        for action, patterns in _STAY_ACTION_PATTERNS.items():
            if any(pattern.search(normalized) for pattern in patterns):
                return action
        return None

    question_action = stay_action(question)
    passage_action = stay_action(passage)
    return (
        question_action is not None
        and passage_action is not None
        and question_action != passage_action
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
        embedder: TextEmbedder | None = None,
        retrieval_mode: str = "keyword",
    ) -> None:
        if retrieval_mode not in {"keyword", "hybrid", "semantic"}:
            raise ValueError("retrieval_mode must be keyword, hybrid, or semantic")
        if retrieval_mode != "keyword" and embedder is None:
            raise ValueError("An embedder is required for semantic retrieval")
        self._documents_directory = documents_directory
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._embedder = embedder
        self._retrieval_mode = retrieval_mode
        self._vectors: dict[str, list[float]] = {}
        self._passages: list[IndexedPassage] = []
        self.rebuild()

    def rebuild(self) -> None:
        """Discard the current index and rebuild it from supported files."""
        self._passages.clear()
        self._vectors.clear()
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
        except ValueError as exc:
            logger.warning(
                "Skipping unreadable document %s: %s", document_path.name, exc
            )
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

        if self._embedder is not None:
            passages = [p for p in self._passages if p.document_id == document_id]
            vectors = self._embedder.embed([passage.text for passage in passages])
            self._vectors.update({p.chunk_id: v for p, v in zip(passages, vectors)})

    def remove_document(self, document_id: str) -> None:
        """Remove all indexed chunks belonging to a document ID."""
        self._passages = [
            passage
            for passage in self._passages
            if passage.document_id != document_id
        ]
        remaining_chunk_ids = {passage.chunk_id for passage in self._passages}
        self._vectors = {
            chunk_id: vector
            for chunk_id, vector in self._vectors.items()
            if chunk_id in remaining_chunk_ids
        }

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Return the best indexed passages for a question."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")

        question_tokens = expand_query_tokens(question)
        if not question_tokens and self._embedder is None:
            return []

        query_vector = (
            self._embedder.embed([question])[0] if self._embedder is not None else None
        )

        results: list[SearchResult] = []
        for passage in self._passages:
            if _checkin_checkout_conflict(question, passage.text):
                continue
            score = score_chunk(question_tokens, passage.text)
            semantic_score = (
                _cosine_similarity(query_vector, self._vectors[passage.chunk_id])
                if query_vector is not None and passage.chunk_id in self._vectors
                else 0.0
            )
            if self._retrieval_mode == "keyword" and score < MINIMUM_RELEVANCE_SCORE:
                continue
            if self._retrieval_mode == "semantic" and (
                semantic_score < MINIMUM_SEMANTIC_SCORE
                and (
                    score < MINIMUM_RELEVANCE_SCORE
                    or semantic_score < MINIMUM_SEMANTIC_WITH_LEXICAL_SUPPORT
                )
            ):
                continue
            if (
                self._retrieval_mode == "hybrid"
                and score < MINIMUM_RELEVANCE_SCORE
                and semantic_score < MINIMUM_HYBRID_SEMANTIC_SCORE
            ):
                continue

            results.append(
                SearchResult(
                    score=score,
                    document_id=passage.document_id,
                    source=passage.source,
                    chunk_id=passage.chunk_id,
                    chunk_index=passage.chunk_index,
                    text=passage.text,
                    semantic_score=semantic_score if query_vector is not None else None,
                )
            )

        results.sort(
            key=lambda result: (
                -self._rank_score(result),
                result.source.casefold(),
                result.chunk_index,
            )
        )
        return results[:top_k]

    def _rank_score(self, result: SearchResult) -> float:
        if self._retrieval_mode == "keyword":
            return float(result.score)
        semantic = result.semantic_score or 0.0
        if self._retrieval_mode == "semantic":
            return semantic
        return 0.5 * min(result.score / 4, 1.0) + 0.5 * semantic


class SQLiteDocumentIndex:
    """Persist prepared chunks locally while keeping source files on disk."""

    def __init__(
        self,
        documents_directory: Path,
        database_path: Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedder: TextEmbedder | None = None,
        retrieval_mode: str = "keyword",
    ) -> None:
        if retrieval_mode not in {"keyword", "hybrid", "semantic"}:
            raise ValueError("retrieval_mode must be keyword, hybrid, or semantic")
        if retrieval_mode != "keyword" and embedder is None:
            raise ValueError("An embedder is required for semantic retrieval")
        self._documents_directory = documents_directory
        self._database_path = database_path
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._embedder = embedder
        self._retrieval_mode = retrieval_mode
        self._vectors: dict[str, list[float]] = {}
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
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (document_id, chunk_index, model_name),
                    FOREIGN KEY (document_id, chunk_index)
                        REFERENCES chunks(document_id, chunk_index)
                        ON DELETE CASCADE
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
        except ValueError as exc:
            logger.warning(
                "Skipping unreadable document %s: %s", document_path.name, exc
            )
            self.remove_document(document_id_for(document_path))
            return

        document_id = document_id_for(document_path)
        content_hash = sha256(content.encode("utf-8")).hexdigest()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT content_hash FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            unchanged = (
                existing is not None
                and existing["content_hash"] == content_hash
            )
            if not unchanged:
                if existing is not None:
                    old_chunks = connection.execute(
                        "SELECT chunk_id FROM chunks WHERE document_id = ?",
                        (document_id,),
                    ).fetchall()
                    for row in old_chunks:
                        self._vectors.pop(row["chunk_id"], None)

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
        if self._embedder is not None:
            self._embed_document_chunks(document_id)

    def _embed_document_chunks(self, document_id: str) -> None:
        if self._embedder is None:
            return
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT chunks.chunk_index, chunks.chunk_id, chunks.text,
                       chunk_embeddings.vector
                FROM chunks
                LEFT JOIN chunk_embeddings
                    ON chunk_embeddings.document_id = chunks.document_id
                    AND chunk_embeddings.chunk_index = chunks.chunk_index
                    AND chunk_embeddings.model_name = ?
                WHERE chunks.document_id = ?
                ORDER BY chunks.chunk_index
                """,
                (self._embedder.model_name, document_id),
            ).fetchall()
            missing = [row for row in rows if row["vector"] is None]
            if missing:
                vectors = self._embedder.embed([row["text"] for row in missing])
                if len(vectors) != len(missing):
                    raise RuntimeError(
                        "Embedding model returned an unexpected vector count"
                    )
                connection.executemany(
                    """
                    INSERT INTO chunk_embeddings
                        (document_id, chunk_index, model_name, vector)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            document_id,
                            row["chunk_index"],
                            self._embedder.model_name,
                            sqlite3.Binary(_serialize_vector(vector)),
                        )
                        for row, vector in zip(missing, vectors)
                    ],
                )
                vectors_by_index = {
                    row["chunk_index"]: vector
                    for row, vector in zip(missing, vectors)
                }
            else:
                vectors_by_index = {}

        for row in rows:
            vector = (
                _deserialize_vector(row["vector"])
                if row["vector"] is not None
                else vectors_by_index[row["chunk_index"]]
            )
            self._vectors[row["chunk_id"]] = vector

    def remove_document(self, document_id: str) -> None:
        """Delete a document record and its chunks from the local database."""
        with self._connect() as connection:
            chunk_ids = connection.execute(
                "SELECT chunk_id FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchall()
            for row in chunk_ids:
                self._vectors.pop(row["chunk_id"], None)
            connection.execute(
                "DELETE FROM documents WHERE document_id = ?", (document_id,)
            )

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Rank persisted chunks with the same deterministic lexical scoring."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")

        question_tokens = expand_query_tokens(question)
        if not question_tokens and self._embedder is None:
            return []

        query_vector = (
            self._embedder.embed([question])[0] if self._embedder is not None else None
        )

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
            if _checkin_checkout_conflict(question, row["text"]):
                continue
            score = score_chunk(question_tokens, row["text"])
            semantic_score = (
                _cosine_similarity(query_vector, self._vectors[row["chunk_id"]])
                if query_vector is not None and row["chunk_id"] in self._vectors
                else 0.0
            )
            if self._retrieval_mode == "keyword" and score < MINIMUM_RELEVANCE_SCORE:
                continue
            if self._retrieval_mode == "semantic" and (
                semantic_score < MINIMUM_SEMANTIC_SCORE
                and (
                    score < MINIMUM_RELEVANCE_SCORE
                    or semantic_score < MINIMUM_SEMANTIC_WITH_LEXICAL_SUPPORT
                )
            ):
                continue
            if (
                self._retrieval_mode == "hybrid"
                and score < MINIMUM_RELEVANCE_SCORE
                and semantic_score < MINIMUM_HYBRID_SEMANTIC_SCORE
            ):
                continue
            results.append(
                SearchResult(
                    score=score,
                    document_id=row["document_id"],
                    source=row["source"],
                    chunk_id=row["chunk_id"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                    semantic_score=semantic_score if query_vector is not None else None,
                )
            )

        results.sort(
            key=lambda result: (
                -self._rank_score(result),
                result.source.casefold(),
                result.chunk_index,
            )
        )
        return results[:top_k]

    def _rank_score(self, result: SearchResult) -> float:
        if self._retrieval_mode == "keyword":
            return float(result.score)
        semantic = result.semantic_score or 0.0
        if self._retrieval_mode == "semantic":
            return semantic
        return 0.5 * min(result.score / 4, 1.0) + 0.5 * semantic
