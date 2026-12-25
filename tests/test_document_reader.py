import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from smart_document_assistant.document_reader import (
    document_id_for,
    extract_document_text,
    find_documents,
    load_document,
    search_documents,
    split_into_chunks,
)


def test_find_documents_returns_supported_files_in_name_order(tmp_path: Path) -> None:
    (tmp_path / "z-last.txt").write_text("last", encoding="utf-8")
    (tmp_path / "a-first.MD").write_text("first", encoding="utf-8")
    (tmp_path / "supported.csv").write_text("name,team\nAva,Support", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    assert [path.name for path in find_documents(tmp_path)] == [
        "a-first.MD",
        "supported.csv",
        "z-last.txt",
    ]


def test_find_documents_returns_empty_for_missing_directory(tmp_path: Path) -> None:
    assert find_documents(tmp_path / "missing") == []


def test_load_document_rejects_unsupported_extension(tmp_path: Path) -> None:
    document = tmp_path / "notes.doc"
    document.write_text("not supported", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document type"):
        load_document(document)


def test_load_document_reads_semicolon_delimited_csv(tmp_path: Path) -> None:
    document = tmp_path / "leave-summary.csv"
    document.write_text(
        "Employee;Leave days\nAva;25\n",
        encoding="utf-8",
    )

    text = load_document(document)

    assert "Employee" in text
    assert "Leave days" in text
    assert "Ava" in text
    assert "25" in text


def test_load_document_reads_tab_delimited_tsv(tmp_path: Path) -> None:
    document = tmp_path / "leave-summary.tsv"
    document.write_text(
        "Employee\tLeave days\nAva\t25\n",
        encoding="utf-8",
    )

    text = load_document(document)

    assert "Employee" in text
    assert "Leave days" in text
    assert "Ava" in text
    assert "25" in text


def test_extract_xls_text_reads_visible_cells_and_skips_hidden_sheets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSheet:
        def __init__(self, name: str, rows: list[list[object]], visibility: int) -> None:
            self.name = name
            self.rows = rows
            self.visibility = visibility
            self.nrows = len(rows)
            self.ncols = max(map(len, rows))

        def cell_value(self, row: int, column: int) -> object:
            return self.rows[row][column]

        def cell_type(self, row: int, column: int) -> int:
            value = self.cell_value(row, column)
            if isinstance(value, bool):
                return 4
            return 2 if value is not None else 0

    class FakeWorkbook:
        datemode = 0

        def __init__(self) -> None:
            self.sheets = [
                FakeSheet(
                    "Leave policy",
                    [["Employee", "Annual leave days"], ["Ava", 25], ["Approved", True]],
                    visibility=0,
                ),
                FakeSheet("Hidden notes", [["private note"]], visibility=1),
            ]
            self.released = False
            self.nsheets = len(self.sheets)

        def sheet_by_index(self, index: int) -> FakeSheet:
            return self.sheets[index]

        def release_resources(self) -> None:
            self.released = True

    workbook = FakeWorkbook()
    fake_xlrd = SimpleNamespace(
        XL_CELL_EMPTY=0,
        XL_CELL_BLANK=6,
        XL_CELL_DATE=3,
        XL_CELL_BOOLEAN=4,
        XL_CELL_ERROR=5,
        biffh=SimpleNamespace(error_text_from_code={}),
        open_workbook=lambda **kwargs: workbook,
        xldate_as_datetime=lambda value, datemode: None,
    )
    monkeypatch.setitem(sys.modules, "xlrd", fake_xlrd)

    text = extract_document_text("leave-summary.xls", b"workbook bytes")

    assert "Sheet 'Leave policy' column headers" in text
    assert "Ava" in text
    assert "25" in text
    assert "true" in text
    assert "Hidden notes" not in text
    assert workbook.released is True


def test_split_into_chunks_applies_overlap() -> None:
    chunks = split_into_chunks(
        "one two three four five six",
        chunk_size=4,
        overlap=1,
    )

    assert chunks == ["one two three four", "four five six"]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (4, -1), (4, 4)],
)
def test_split_into_chunks_rejects_invalid_settings(
    chunk_size: int,
    overlap: int,
) -> None:
    with pytest.raises(ValueError):
        split_into_chunks("some text", chunk_size, overlap)


def test_document_id_is_stable_across_filename_case() -> None:
    assert document_id_for(Path("Policy.MD")) == document_id_for(Path("policy.md"))


def test_search_returns_ranked_passages_with_source_metadata(
    tmp_path: Path,
) -> None:
    policy = tmp_path / "leave-policy.md"
    policy.write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )
    hours = tmp_path / "working-hours.txt"
    hours.write_text("Office hours are 09:00 to 17:00.", encoding="utf-8")

    results = search_documents(
        "How many annual leave days are available?",
        [hours, policy],
    )

    assert results
    assert results[0].source == "leave-policy.md"
    assert results[0].score >= 2
    assert results[0].document_id == document_id_for(policy)
    assert results[0].chunk_id
    assert results[0].chunk_index == 1


def test_search_expands_known_leave_policy_paraphrases(tmp_path: Path) -> None:
    policy = tmp_path / "leave-policy.md"
    policy.write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )

    results = search_documents(
        "What amount of time off is granted annually?",
        [policy],
    )

    assert results
    assert results[0].source == "leave-policy.md"


def test_search_skips_empty_documents_and_returns_no_unrelated_matches(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    unrelated = tmp_path / "hours.md"
    unrelated.write_text("Office hours are 09:00 to 17:00.", encoding="utf-8")

    assert search_documents(
        "What is the headquarters address?",
        [empty, unrelated],
    ) == []
