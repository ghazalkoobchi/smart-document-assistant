"""Local document discovery, chunking, and lexical retrieval."""

from dataclasses import dataclass
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
import unicodedata
from zipfile import BadZipFile, ZipFile

TEXT_EXTENSIONS = {".md", ".txt"}
TABULAR_TEXT_EXTENSIONS = {".csv", ".tsv"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | TABULAR_TEXT_EXTENSIONS | {
    ".pdf", ".docx", ".xls", ".xlsx"
}
MAX_DOCUMENT_BYTES = 1_000_000
MAX_PDF_PAGES = 100
MAX_DOCX_UNCOMPRESSED_BYTES = 10_000_000
MAX_XLSX_UNCOMPRESSED_BYTES = 10_000_000
MAX_XLSX_SHEETS = 50
MAX_XLSX_CELLS = 100_000
MAX_XLSX_ITERATED_CELLS = 1_000_000
MAX_XLS_SHEETS = 50
MAX_XLS_CELLS = 100_000
MAX_XLS_ITERATED_CELLS = 1_000_000
MAX_DELIMITED_ROWS = 100_000
MAX_DELIMITED_CELLS = 1_000_000
DEFAULT_CHUNK_SIZE = 80
DEFAULT_CHUNK_OVERLAP = 12
MINIMUM_RELEVANCE_SCORE = 2

# Small, explicit query aliases for the sample policy vocabulary. Keep these
# conservative: query expansion should help with known paraphrases without
# turning retrieval into an opaque or overly broad search.
QUERY_SYNONYMS = {
    "annually": {"annual", "yearly"},
    "yearly": {"annual", "annually"},
    "vacation": {"leave"},
    "holiday": {"leave"},
    "holidays": {"leave"},
    "granted": {"receive", "received"},
}
QUERY_PHRASE_SYNONYMS = {
    ("time", "off"): {"leave"},
    ("stay", "hotel", "room"): {"check out"},
}

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "is", "it", "many", "of", "on", "or",
    "should", "the", "to", "was", "what", "when", "where", "which",
    "who", "why", "with",
}

SPANISH_STOP_WORDS = {
    "a", "al", "algo", "algunas", "algunos", "como", "con", "cual",
    "cuando", "de", "del", "donde", "el", "ella", "ellas", "ellos",
    "en", "es", "esa", "esas", "ese", "eso", "esos", "esta", "estas",
    "este", "esto", "estos", "la", "las", "lo", "los", "mas", "mi",
    "mis", "muchas", "muchos", "o", "para", "pero", "por", "que", "se",
    "su", "sus", "un", "una", "unas", "uno", "unos", "y",
}

PERSIAN_STOP_WORDS = {
    "از", "با", "برای", "به", "تا", "در", "را", "روی", "و", "یک",
    "این", "آن", "او", "ما", "شما", "آنها", "چه", "چند", "چگونه",
    "کجا", "کی", "آیا", "هم", "اما",
}

ALL_STOP_WORDS = STOP_WORDS | SPANISH_STOP_WORDS | PERSIAN_STOP_WORDS
_PERSIAN_TRANSLATION = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ـ": "",
    "\u200c": " ",
    "\u200d": "",
})


@dataclass(frozen=True)
class SearchResult:
    """One retrieved passage and the metadata needed to cite its source."""

    score: int
    document_id: str
    source: str
    chunk_id: str
    chunk_index: int
    text: str
    semantic_score: float | None = None


def document_id_for(path: Path) -> str:
    """Return a stable ID derived from a document's case-insensitive filename."""
    normalized_name = path.name.casefold()
    return sha256(normalized_name.encode("utf-8")).hexdigest()[:16]


def chunk_id_for(document_id: str, chunk_index: int, text: str) -> str:
    """Return a stable ID for one chunk within a document."""
    chunk_material = f"{document_id}:{chunk_index}:{text}"
    return sha256(chunk_material.encode("utf-8")).hexdigest()[:16]


def find_documents(directory: Path) -> list[Path]:
    """Find supported files directly inside a directory in stable name order."""
    if not directory.is_dir():
        return []

    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def load_document(file_path: Path) -> str:
    """Extract text from a supported local document without executing its content."""
    if file_path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document type: {file_path.suffix}")

    content = file_path.read_bytes()
    if len(content) > MAX_DOCUMENT_BYTES:
        raise ValueError("Document exceeds the 1 MB size limit")
    return extract_document_text(file_path.name, content)


def extract_document_text(filename: str, content: bytes) -> str:
    """Extract text from a supported file without executing document content."""
    extension = Path(filename).suffix.casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document type: {extension}")
    if not content:
        raise ValueError("Document content cannot be empty")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise ValueError("Document exceeds the 1 MB size limit")

    if extension in TEXT_EXTENSIONS:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must use UTF-8 encoding") from exc

    if extension in TABULAR_TEXT_EXTENSIONS:
        return _extract_delimited_text(extension, content)

    if extension == ".pdf":
        return _extract_pdf_text(content)
    if extension == ".docx":
        return _extract_docx_text(content)
    if extension == ".xls":
        return _extract_xls_text(content)
    return _extract_xlsx_text(content)


def _extract_pdf_text(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires the pypdf dependency. Install it with "
            "'pip install -e .'."
        ) from exc

    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise ValueError("Password-protected PDF files are not supported")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError("PDF files are limited to 100 pages")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The PDF could not be read") from exc

    if not text.strip():
        raise ValueError("The PDF contains no extractable text; scanned PDFs need OCR")
    return text


def _extract_delimited_text(extension: str, content: bytes) -> str:
    """Render UTF-8 CSV/TSV rows as searchable, labeled text."""
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV and TSV documents must use UTF-8 encoding") from exc

    if extension == ".tsv":
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(
                decoded[:8_192], delimiters=",;"
            ).delimiter
        except csv.Error:
            delimiter = ","
    try:
        rows = csv.reader(StringIO(decoded, newline=""), delimiter=delimiter, strict=True)
        output: list[str] = []
        row_count = 0
        cell_count = 0
        for row_count, row in enumerate(rows, start=1):
            if row_count > MAX_DELIMITED_ROWS:
                raise ValueError("CSV and TSV files are limited to 100,000 rows")
            cell_count += len(row)
            if cell_count > MAX_DELIMITED_CELLS:
                raise ValueError("CSV and TSV files exceed the cell limit")
            rendered_cells = [
                f"Column {_excel_column_name(index)}: {value.strip()}"
                for index, value in enumerate(row, start=1)
                if value.strip()
            ]
            if rendered_cells:
                output.append(f"Row {row_count}: " + "; ".join(rendered_cells))
    except csv.Error as exc:
        raise ValueError("The CSV or TSV file is malformed") from exc

    text = "\n".join(output)
    if not text:
        raise ValueError("The CSV or TSV file contains no readable cell values")
    return text


def _extract_docx_text(content: bytes) -> str:
    try:
        with ZipFile(BytesIO(content)) as archive:
            files = archive.infolist()
            if len(files) > 1_000:
                raise ValueError("The DOCX file contains too many internal files")
            if sum(item.file_size for item in files) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("DOCX expands beyond the 10 MB extraction limit")
    except (BadZipFile, OSError) as exc:
        raise ValueError("The DOCX file is invalid or damaged") from exc

    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "DOCX support requires the python-docx dependency. Install it with "
            "'pip install -e .'."
        ) from exc

    try:
        document = Document(BytesIO(content))
        blocks: list[str] = []
        for item in document.iter_inner_content():
            if hasattr(item, "rows"):
                blocks.extend(
                    " | ".join(cell.text.strip() for cell in row.cells)
                    for row in item.rows
                )
            elif item.text.strip():
                blocks.append(item.text.strip())
    except Exception as exc:
        raise ValueError("The DOCX file could not be read") from exc

    text = "\n".join(block for block in blocks if block)
    if not text.strip():
        raise ValueError("The DOCX file contains no extractable text")
    return text


def _extract_xlsx_text(content: bytes) -> str:
    try:
        with ZipFile(BytesIO(content)) as archive:
            files = archive.infolist()
            if len(files) > 1_000:
                raise ValueError("The XLSX workbook contains too many internal files")
            if sum(item.file_size for item in files) > MAX_XLSX_UNCOMPRESSED_BYTES:
                raise ValueError("XLSX expands beyond the 10 MB extraction limit")
            if "xl/workbook.xml" not in archive.namelist():
                raise ValueError("The XLSX workbook is invalid or damaged")
    except (BadZipFile, OSError) as exc:
        raise ValueError("The XLSX workbook is invalid or damaged") from exc

    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError(
            "XLSX support requires the openpyxl dependency. Install it with "
            "'pip install -e .'."
        ) from exc

    values_workbook = None
    formulas_workbook = None
    try:
        values_workbook = load_workbook(
            BytesIO(content), read_only=True, data_only=True, keep_links=False
        )
        formulas_workbook = load_workbook(
            BytesIO(content), read_only=True, data_only=False, keep_links=False
        )

        visible_sheets = [
            sheet
            for sheet in values_workbook.worksheets
            if sheet.sheet_state == "visible"
        ]
        formula_sheets = {
            sheet.title: sheet for sheet in formulas_workbook.worksheets
        }
        if not visible_sheets:
            raise ValueError("The XLSX workbook has no visible worksheets")
        if len(visible_sheets) > MAX_XLSX_SHEETS:
            raise ValueError("XLSX workbooks are limited to 50 visible worksheets")

        extracted_lines: list[str] = []
        non_empty_cell_count = 0
        iterated_cell_count = 0
        for value_sheet in visible_sheets:
            formula_sheet = formula_sheets[value_sheet.title]
            row_count = value_sheet.max_row or 0
            column_count = value_sheet.max_column or 0
            if row_count * column_count > MAX_XLSX_ITERATED_CELLS:
                raise ValueError(
                    f"Worksheet '{value_sheet.title}' exceeds the cell scan limit"
                )

            headers: dict[int, str] = {}
            header_row_index: int | None = None
            sheet_lines: list[str] = []
            value_rows = value_sheet.iter_rows()
            formula_rows = formula_sheet.iter_rows()
            for row_index, (value_row, formula_row) in enumerate(
                zip(value_rows, formula_rows), start=1
            ):
                iterated_cell_count += len(value_row)
                if iterated_cell_count > MAX_XLSX_ITERATED_CELLS:
                    raise ValueError("XLSX workbooks exceed the cell scan limit")
                values = [cell.value for cell in value_row]
                if header_row_index is None and row_index <= 10:
                    text_headers = {
                        column_index: value.strip()
                        for column_index, value in enumerate(values, start=1)
                        if isinstance(value, str) and value.strip()
                    }
                    if len(text_headers) >= 2:
                        headers = text_headers
                        header_row_index = row_index
                        header_text = "; ".join(
                            f"{get_column_letter(column)}={label}"
                            for column, label in headers.items()
                        )
                        sheet_lines.append(
                            f"Sheet '{value_sheet.title}' column headers: {header_text}"
                        )
                        continue

                row_values: list[str] = []
                for column_index, (value_cell, formula_cell) in enumerate(
                    zip(value_row, formula_row), start=1
                ):
                    value = value_cell.value
                    formula = (
                        formula_cell.value
                        if formula_cell.data_type == "f"
                        and isinstance(formula_cell.value, str)
                        else None
                    )
                    if value is None and formula is None:
                        continue

                    non_empty_cell_count += 1
                    if non_empty_cell_count > MAX_XLSX_CELLS:
                        raise ValueError(
                            "XLSX workbooks are limited to 100,000 populated cells"
                        )

                    column_letter = get_column_letter(column_index)
                    label = headers.get(column_index, f"Column {column_letter}")
                    if formula:
                        if value is None:
                            rendered_value = f"formula {formula} (no cached result)"
                        else:
                            rendered_value = (
                                f"{value} (cached result; formula {formula})"
                            )
                    else:
                        rendered_value = str(value)
                    row_values.append(
                        f"{label} ({column_letter}{row_index}): {rendered_value}"
                    )

                if row_values:
                    sheet_lines.append(
                        f"Sheet '{value_sheet.title}' row {row_index}: "
                        + "; ".join(row_values)
                    )

            extracted_lines.extend(sheet_lines)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The XLSX workbook could not be read") from exc
    finally:
        if values_workbook is not None:
            values_workbook.close()
        if formulas_workbook is not None:
            formulas_workbook.close()

    text = "\n".join(extracted_lines)
    if not text.strip() or non_empty_cell_count == 0:
        raise ValueError("The XLSX workbook contains no readable cell values")
    return text


def _extract_xls_text(content: bytes) -> str:
    """Extract visible cell values from a legacy Excel workbook."""
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError(
            "XLS support requires the xlrd dependency; install it with: pip install -e ."
        ) from exc

    workbook = None
    try:
        workbook = xlrd.open_workbook(file_contents=content, on_demand=True)
        visible_sheets = []
        for index in range(workbook.nsheets):
            sheet = workbook.sheet_by_index(index)
            if sheet.visibility == 0:
                visible_sheets.append(sheet)
        if not visible_sheets:
            raise ValueError("The XLS workbook has no visible worksheets")
        if len(visible_sheets) > MAX_XLS_SHEETS:
            raise ValueError("XLS workbooks are limited to 50 visible worksheets")

        output: list[str] = []
        populated_cells = 0
        iterated_cells = 0
        for sheet in visible_sheets:
            if sheet.nrows * sheet.ncols > MAX_XLS_ITERATED_CELLS:
                raise ValueError(
                    f"Worksheet '{sheet.name}' exceeds the cell scan limit"
                )

            headers: dict[int, str] = {}
            header_row_index: int | None = None
            sheet_lines: list[str] = []
            for row_index in range(sheet.nrows):
                iterated_cells += sheet.ncols
                if iterated_cells > MAX_XLS_ITERATED_CELLS:
                    raise ValueError("XLS workbooks exceed the cell scan limit")

                row_values = [sheet.cell_value(row_index, col) for col in range(sheet.ncols)]
                if header_row_index is None and row_index < 10:
                    text_headers = {
                        column: value.strip()
                        for column, value in enumerate(row_values, start=1)
                        if isinstance(value, str) and value.strip()
                    }
                    if len(text_headers) >= 2:
                        headers = text_headers
                        header_row_index = row_index
                        sheet_lines.append(
                            f"Sheet '{sheet.name}' column headers: "
                            + "; ".join(
                                f"{_excel_column_name(column)}={label}"
                                for column, label in headers.items()
                            )
                        )
                        continue

                rendered_row: list[str] = []
                for column_index, value in enumerate(row_values, start=1):
                    cell_type = sheet.cell_type(row_index, column_index - 1)
                    if cell_type in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                        continue
                    populated_cells += 1
                    if populated_cells > MAX_XLS_CELLS:
                        raise ValueError(
                            "XLS workbooks are limited to 100,000 populated cells"
                        )

                    if cell_type == xlrd.XL_CELL_DATE:
                        value = xlrd.xldate_as_datetime(value, workbook.datemode).isoformat()
                    elif cell_type == xlrd.XL_CELL_BOOLEAN:
                        value = "true" if value else "false"
                    elif cell_type == xlrd.XL_CELL_ERROR:
                        value = xlrd.biffh.error_text_from_code.get(
                            value, "Excel error"
                        )

                    column_name = _excel_column_name(column_index)
                    label = headers.get(column_index, f"Column {column_name}")
                    rendered_row.append(
                        f"{label} ({column_name}{row_index + 1}): {value}"
                    )

                if rendered_row:
                    sheet_lines.append(
                        f"Sheet '{sheet.name}' row {row_index + 1}: "
                        + "; ".join(rendered_row)
                    )
            output.extend(sheet_lines)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "The XLS workbook is invalid, damaged, or password protected"
        ) from exc
    finally:
        if workbook is not None:
            workbook.release_resources()

    text = "\n".join(output)
    if not text.strip() or populated_cells == 0:
        raise ValueError("The XLS workbook contains no readable cell values")
    return text


def _excel_column_name(column_number: int) -> str:
    """Convert a one-based Excel column number to its letter label."""
    name = ""
    while column_number:
        column_number, remainder = divmod(column_number - 1, 26)
        name = chr(65 + remainder) + name
    return name


def split_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text by words into overlapping, non-empty passages."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")

    words = text.split()
    step = chunk_size - overlap
    chunks: list[str] = []
    seen_chunks: set[str] = set()

    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk and chunk not in seen_chunks:
            chunks.append(chunk)
            seen_chunks.add(chunk)

    return chunks


def tokenize(text: str) -> set[str]:
    """Normalize Unicode text into unique words, excluding common stop words."""
    tokens = set(re.findall(r"\w+", normalize_text(text)))
    return tokens - ALL_STOP_WORDS


def normalize_text(text: str) -> str:
    """Normalize Unicode, Persian letter variants, marks, and decimal digits."""
    normalized = unicodedata.normalize("NFKC", text).translate(_PERSIAN_TRANSLATION)
    characters: list[str] = []
    for character in normalized:
        if unicodedata.category(character) == "Mn":
            continue
        try:
            characters.append(str(unicodedata.decimal(character)))
        except ValueError:
            characters.append(character)
    return "".join(characters).casefold()


def expand_query_tokens(question: str) -> set[str]:
    """Add a few curated aliases to the question's lexical terms."""
    question_tokens = tokenize(question)
    expanded_tokens = set(question_tokens)
    for token in question_tokens:
        expanded_tokens.update(QUERY_SYNONYMS.get(token, set()))

    for phrase_tokens, aliases in QUERY_PHRASE_SYNONYMS.items():
        if set(phrase_tokens).issubset(question_tokens):
            for alias in aliases:
                expanded_tokens.update(tokenize(alias))

    return expanded_tokens


def score_chunk(question_tokens: set[str], chunk_text: str) -> int:
    """Score a passage by the number of expanded query terms it contains."""
    return len(question_tokens & tokenize(chunk_text))


def search_documents(
    question: str,
    document_paths: list[Path],
    top_k: int | None = 3,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[SearchResult]:
    """Return the best matching chunks, including stable source identifiers."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be greater than zero")

    question_tokens = expand_query_tokens(question)
    if not question_tokens:
        return []

    matches: list[SearchResult] = []

    for document_path in document_paths:
        try:
            content = load_document(document_path)
        except FileNotFoundError:
            continue

        if not content.strip():
            continue

        document_id = document_id_for(document_path)
        chunks = split_into_chunks(content, chunk_size, overlap)

        for chunk_index, chunk_text in enumerate(chunks, start=1):
            score = score_chunk(question_tokens, chunk_text)
            if score < MINIMUM_RELEVANCE_SCORE:
                continue

            matches.append(
                SearchResult(
                    score=score,
                    document_id=document_id,
                    source=document_path.name,
                    chunk_id=chunk_id_for(document_id, chunk_index, chunk_text),
                    chunk_index=chunk_index,
                    text=chunk_text,
                )
            )

    matches.sort(
        key=lambda result: (-result.score, result.source.casefold(), result.chunk_index)
    )
    return matches if top_k is None else matches[:top_k]


def main() -> None:
    """Run the small interactive command-line search demo."""
    documents_directory = Path(__file__).resolve().parent / "data" / "documents"
    document_paths = find_documents(documents_directory)

    if not document_paths:
        print(f"No supported documents found in {documents_directory}.")
        return

    question = input("Ask a question: ").strip()
    if not question:
        print("Please enter a question.")
        return

    matches = search_documents(question, document_paths)
    if not matches:
        print("No matching passages found.")
        return

    for result in matches:
        print(
            f"\n--- {result.source} | chunk {result.chunk_index} "
            f"| score {result.score} ---"
        )
        print(result.text)


if __name__ == "__main__":
    main()
