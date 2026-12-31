"""OCR fallback for scanned PDF pages (Tesseract, rendered with PDFium)."""

import threading

import pypdfium2
import pytesseract

from app.core.errors import FileTooLargeError

_MIN_TEXT_CHARS = 20
_MAX_SIDE_PIXELS = 3000
_PDFIUM_LOCK = threading.Lock()  # PDFium is not thread-safe


class OCR:
    def __init__(self, language: str = "eng", max_pages: int = 20) -> None:
        self._language = language
        self._max_pages = max_pages

    def fill(self, pdf: bytes, pages: list[str]) -> list[str]:
        """Replace pages that have almost no text layer with OCR output."""
        scanned = [i for i, text in enumerate(pages) if len(text.strip()) < _MIN_TEXT_CHARS]
        if len(scanned) > self._max_pages:
            raise FileTooLargeError(f"More than {self._max_pages} pages need OCR.")
        result = list(pages)
        for index in scanned:
            with _PDFIUM_LOCK:
                document = pypdfium2.PdfDocument(pdf)
                try:
                    page = document[index]
                    scale = min(200 / 72, _MAX_SIDE_PIXELS / max(page.get_size()))
                    image = page.render(scale=scale).to_pil()
                finally:
                    document.close()
            text = pytesseract.image_to_string(image, lang=self._language, timeout=60)
            if len(text.strip()) > len(result[index].strip()):
                result[index] = text
        return result
