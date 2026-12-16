from pathlib import Path

from smart_document_assistant.document_reader import document_id_for
from smart_document_assistant.retrieval import (
    InMemoryDocumentIndex,
    SQLiteDocumentIndex,
)


def test_index_builds_chunks_from_documents_on_startup(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    policy = documents / "leave-policy.md"
    policy.write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )

    index = InMemoryDocumentIndex(documents)
    results = index.search("How many annual leave days are available?")

    assert results
    assert results[0].source == "leave-policy.md"
    assert results[0].document_id == document_id_for(policy)
    assert results[0].chunk_id


def test_sqlite_index_finds_known_leave_policy_paraphrase(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    policy = documents / "leave-policy.md"
    policy.write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )
    index = SQLiteDocumentIndex(documents, tmp_path / "document-index.sqlite3")

    results = index.search("What amount of time off is granted annually?")

    assert results
    assert results[0].source == "leave-policy.md"


def test_index_refreshes_and_removes_a_document(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    policy = documents / "policy.txt"
    policy.write_text("Annual leave is 25 days.", encoding="utf-8")
    index = InMemoryDocumentIndex(documents)

    policy.write_text("Annual leave is 30 days.", encoding="utf-8")
    index.index_document(policy)
    updated = index.search("How many annual leave days are there?")

    assert updated
    assert "30" in updated[0].text
    assert "25" not in updated[0].text

    index.remove_document(document_id_for(policy))
    assert index.search("How many annual leave days are there?") == []


def test_index_ignores_empty_documents(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "empty.txt").write_text("  \n", encoding="utf-8")
    index = InMemoryDocumentIndex(documents)

    assert index.search("What is the office location?") == []


def test_sqlite_index_keeps_chunks_after_recreation(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    policy = documents / "leave-policy.md"
    policy.write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )
    database = tmp_path / "document-index.sqlite3"

    first_index = SQLiteDocumentIndex(documents, database)
    initial_results = first_index.search("How many annual leave days are available?")
    second_index = SQLiteDocumentIndex(documents, database)
    restarted_results = second_index.search("How many annual leave days are available?")

    assert restarted_results == initial_results
    assert restarted_results[0].source == "leave-policy.md"


def test_sqlite_index_refreshes_changed_files_and_removes_deleted_files(
    tmp_path: Path,
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    policy = documents / "policy.txt"
    policy.write_text("Annual leave is 25 days.", encoding="utf-8")
    database = tmp_path / "document-index.sqlite3"
    SQLiteDocumentIndex(documents, database)

    policy.write_text("Annual leave is 30 days.", encoding="utf-8")
    refreshed_index = SQLiteDocumentIndex(documents, database)
    updated = refreshed_index.search("How many annual leave days are available?")

    assert updated
    assert "30" in updated[0].text
    assert "25" not in updated[0].text

    policy.unlink()
    restarted_index = SQLiteDocumentIndex(documents, database)
    assert restarted_index.search("How many annual leave days are available?") == []
