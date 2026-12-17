"""Small, deterministic safety checks for data sent to or returned by an LLM."""

import re

from .document_reader import ALL_STOP_WORDS, SearchResult, normalize_text

REDACTED_MARKER = "[REDACTED]"

_SENSITIVE_PATTERNS = (
    re.compile(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----.*?-----END "
        r"(?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
        re.DOTALL,
    ),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|password|passwd|secret|access[_ -]?token|"
        r"refresh[_ -]?token)\b\s*[:=]\s*(?:\"[^\"\r\n]*\"|"
        r"'[^'\r\n]*'|[^\s,;]+)"
    ),
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
)

_ZERO_MINUTE_TIME = re.compile(
    r"\b(\d{1,2}):00\s*([ap])\.?m\.?\b", re.IGNORECASE
)


def redact_sensitive_data(text: str) -> str:
    """Mask common credentials, private keys, and email addresses before an LLM call."""
    redacted = text
    for pattern in _SENSITIVE_PATTERNS:
        redacted = pattern.sub(REDACTED_MARKER, redacted)
    return redacted


def contains_sensitive_data(text: str) -> bool:
    """Return whether text still contains a value covered by our redaction rules."""
    return redact_sensitive_data(text) != text


def is_answer_supported_by_passages(
    answer: str, passages: list[SearchResult]
) -> bool:
    """Check that every meaningful answer token occurs in retrieved evidence.

    This allows short, natural rewordings while rejecting answers that introduce
    names, dates, numbers, or other content absent from the source passages.
    """
    answer_tokens = _comparison_tokens(answer)
    answer_content = set(answer_tokens) - ALL_STOP_WORDS
    if not answer_content:
        return False

    for passage in passages:
        source_tokens = _comparison_tokens(redact_sensitive_data(passage.text))
        if answer_content.issubset(set(source_tokens)):
            return True
    return False


def _comparison_tokens(text: str) -> list[str]:
    normalized_text = normalize_text(text)
    normalized = _ZERO_MINUTE_TIME.sub(r"\1 \2m", normalized_text)
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


