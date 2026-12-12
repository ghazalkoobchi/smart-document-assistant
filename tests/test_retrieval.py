from pathlib import Path

from document_reader import document_id_for
from retrieval import InMemoryDocumentIndex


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
