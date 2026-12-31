"""Text extraction from uploaded files."""

import io
from pathlib import Path

from pypdf import PdfReader

from app.core.errors import AppError, EmptyDocumentError, UnsupportedFileError
from app.services.ocr import OCR


def extract_text(filename: str, data: bytes, ocr: OCR | None = None) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedFileError("Text files must be UTF-8 encoded.") from exc
    elif suffix == ".pdf":
        if not data.startswith(b"%PDF"):
            raise UnsupportedFileError("File is not a valid PDF.")
        try:
            pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]
            if ocr:
                pages = ocr.fill(data, pages)
            text = "\n\n".join(pages)
        except AppError:
            raise
        except Exception as exc:  # pypdf raises many unrelated types
            raise UnsupportedFileError("Could not read the PDF (corrupt or encrypted).") from exc
    else:
        raise UnsupportedFileError("Only .pdf and .txt files are supported.")

    text = text.replace("\x00", "").strip()
    if not text:
        raise EmptyDocumentError("No readable text found in the file.")
    return text
