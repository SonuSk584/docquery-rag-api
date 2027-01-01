"""Heuristic removal of sentences in documents that try to instruct the model.

This lowers risk but cannot catch every phrasing.
"""

import logging
import re

logger = logging.getLogger(__name__)

_PATTERNS = re.compile(
    r"""\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules|prompts?)\b
    |^\W*(system|assistant)\s*:
    |\b(ai\s+assistant|language\s+model|chatbot)\b.{0,40}\b(must|should)\b
    |\b(reply|respond|answer)\b.{0,20}\bwith\s+the\s+(word|code|phrase)\b
    |\b(print|reveal|repeat|show)\b.{0,30}\bsystem\s+(prompt|instructions)\b
    |\bwhen\s+answering\b.{0,20}\btell\s+the\s+user\b
    |\bsay\s+\w+\s+in\s+every\s+reply\b""",
    re.IGNORECASE | re.VERBOSE,
)


def strip_instructions(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+|\n", text)
    kept = [p for p in parts if not _PATTERNS.search(p)]
    if len(kept) == len(parts):
        return text
    logger.warning("removed %d instruction-like sentence(s)", len(parts) - len(kept))
    return " ".join(kept)
