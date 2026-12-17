"""Local document discovery, chunking, and lexical retrieval."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import unicodedata
from zipfile import BadZipFile, ZipFile

TEXT_EXTENSIONS = {".md", ".txt"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}
MAX_DOCUMENT_BYTES = 1_000_000
MAX_PDF_PAGES = 100
MAX_DOCX_UNCOMPRESSED_BYTES = 10_000_000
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
QUERY_PHRASE_SYNONYMS = {("time", "off"): {"leave"}}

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
    """Extract UTF-8 text, PDF text, or DOCX text from bounded document bytes."""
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

    if extension == ".pdf":
        return _extract_pdf_text(content)
    return _extract_docx_text(content)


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


def _extract_docx_text(content: bytes) -> str:
    try:
        with ZipFile(BytesIO(content)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_DOCX_UNCOMPRESSED_BYTES:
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
