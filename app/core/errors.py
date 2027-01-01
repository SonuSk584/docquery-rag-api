"""Domain errors, mapped to HTTP responses in `app.main`."""


class AppError(Exception):
    status_code: int = 500


class UnsupportedFileError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class EmptyDocumentError(AppError):
    status_code = 422


class LLMError(AppError):
    status_code = 502


class SessionBusyError(AppError):
    status_code = 409


class SlotTakenError(AppError):
    status_code = 409


class DocumentBusyError(AppError):
    status_code = 409


class EmbeddingError(AppError):
    status_code = 503
