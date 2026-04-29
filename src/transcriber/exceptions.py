class TranscriberError(Exception):
    """Base application error."""


class InputValidationError(TranscriberError):
    """Raised when CLI inputs are invalid."""


class DependencyError(TranscriberError):
    """Raised when an external dependency is missing or unusable."""


class ModelLoadError(TranscriberError):
    """Raised when a model cannot be loaded."""

    def __init__(self, message: str, *, cause: Exception | None = None) -> None:
        self.cause = cause
        if cause is not None:
            message = f"{message} Causa original: {cause}"
        super().__init__(message)


class DiarizationConfigError(TranscriberError):
    """Raised when diarization config is invalid."""
