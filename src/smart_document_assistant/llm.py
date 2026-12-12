"""Provider-independent language model interfaces and errors."""

from typing import Protocol

from .document_reader import SearchResult


class LLMError(RuntimeError):
    """Base class for expected language model failures."""


class LLMConfigurationError(LLMError):
    """Raised when the model provider is not configured correctly."""


class LLMAuthenticationError(LLMError):
    """Raised when the provider rejects the configured credentials."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rate-limits a request."""


class LLMTimeoutError(LLMError):
    """Raised when the provider does not respond before the timeout."""


class LLMUnavailableError(LLMError):
    """Raised when the provider cannot be reached or returns a server error."""


class LLMInvalidResponseError(LLMError):
    """Raised when a provider response has an unexpected shape or no text."""


class AnswerGenerator(Protocol):
    """Contract that any model provider must implement."""

    def generate(self, question: str, passages: list[SearchResult]) -> str:
        """Generate an answer using only the supplied retrieved passages."""
