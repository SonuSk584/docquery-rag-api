"""Two selectable chunking strategies."""

import re
from collections.abc import Callable

from app.schemas.api import ChunkingStrategy

Chunker = Callable[[str, int, int], list[str]]


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Sliding character window with overlap."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks: list[str] = []
    for start in range(0, len(text), size - overlap):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def _split(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into units no longer than `size`, preferring natural boundaries."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]
    head, *tail = separators
    return [unit for part in re.split(head, text) for unit in _split(part, size, tuple(tail))]


def recursive_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs, then sentences, then words; overlap by trailing units."""
    separators = (r"\n\s*\n", r"(?<=[.!?])\s+", r"\s+")
    units = [u.strip() for u in _split(text, size, separators) if u.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and len(" ".join([*current, unit])) > size:
            chunks.append(" ".join(current))
            carried: list[str] = []
            for previous in reversed(current):
                candidate = [previous, *carried]
                if len(" ".join(candidate)) > overlap or len(" ".join([*candidate, unit])) > size:
                    break
                carried = candidate
            current = carried
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


CHUNKERS: dict[ChunkingStrategy, Chunker] = {
    ChunkingStrategy.FIXED: fixed_chunks,
    ChunkingStrategy.RECURSIVE: recursive_chunks,
}
