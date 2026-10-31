"""Custom exceptions. Raised in adapters/services, caught once at the CLI edge."""


class AppError(Exception):
    """Base class for every error this project raises on purpose."""


class UpstreamLLMError(AppError):
    """An LLM provider failed after retries were exhausted."""

    def __init__(self, provider: str, status: int, detail: str) -> None:
        super().__init__(f"{provider} returned {status}: {detail}")
        self.provider = provider
        self.status = status
        self.detail = detail


class ExtractionError(AppError):
    """Model output could not be turned into a valid ``Invoice``."""
