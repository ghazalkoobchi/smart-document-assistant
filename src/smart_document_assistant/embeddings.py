"""Optional local text embeddings used by semantic retrieval."""

from collections.abc import Sequence
from pathlib import Path
import os

from .document_reader import normalize_text

DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


class LocalTextEmbedder:
    """Generate vectors locally through FastEmbed's ONNX runtime."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "Semantic retrieval requires the optional 'semantic' dependency. "
                "Install it with: pip install -e '.[semantic]'"
            ) from exc

        cache_dir = os.getenv("FASTEMBED_CACHE_PATH")
        options = {"cache_dir": Path(cache_dir)} if cache_dir else {}
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, **options)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return normalized vectors for each input text."""
        return [
            [float(value) for value in vector]
            for vector in self._model.embed([normalize_text(text) for text in texts])
        ]
