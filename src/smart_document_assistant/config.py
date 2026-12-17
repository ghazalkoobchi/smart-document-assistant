"""Application settings loaded from environment variables."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Runtime configuration; the LLM remains disabled without an API key."""

    openai_api_key: str | None
    openai_model: str
    openai_timeout_seconds: float
    api_basic_username: str | None = None
    api_basic_password: str | None = None
    retrieval_mode: str = "keyword"
    embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


def load_settings() -> Settings:
    """Load settings, optionally reading a local .env when python-dotenv exists."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv()

    timeout_value = os.getenv("OPENAI_TIMEOUT_SECONDS", "30")
    try:
        timeout = float(timeout_value)
    except ValueError as exc:
        raise ValueError("OPENAI_TIMEOUT_SECONDS must be a number") from exc

    if timeout <= 0:
        raise ValueError("OPENAI_TIMEOUT_SECONDS must be greater than zero")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-6.3-astra").strip()
    basic_username = os.getenv("API_BASIC_USERNAME", "").strip()
    basic_password = os.getenv("API_BASIC_PASSWORD", "")
    retrieval_mode = os.getenv("RETRIEVAL_MODE", "keyword").strip().casefold()
    embedding_model = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ).strip()
    if not model:
        raise ValueError("OPENAI_MODEL cannot be blank")
    if bool(basic_username) != bool(basic_password):
        raise ValueError(
            "API_BASIC_USERNAME and API_BASIC_PASSWORD must be configured together"
        )
    if retrieval_mode not in {"keyword", "hybrid", "semantic"}:
        raise ValueError("RETRIEVAL_MODE must be keyword, hybrid, or semantic")
    if not embedding_model:
        raise ValueError("EMBEDDING_MODEL cannot be blank")

    return Settings(
        openai_api_key=api_key or None,
        openai_model=model,
        openai_timeout_seconds=timeout,
        api_basic_username=basic_username or None,
        api_basic_password=basic_password or None,
        retrieval_mode=retrieval_mode,
        embedding_model=embedding_model,
    )
