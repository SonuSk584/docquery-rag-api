import asyncio
import io
import shutil

import pytest
from fakeredis import FakeAsyncRedis
from PIL import Image, ImageDraw, ImageFont

from app.core.errors import SessionBusyError
from app.repositories.memory import ChatMemory
from app.schemas.api import SessionState
from app.services.extraction import extract_text
from app.services.ocr import OCR
from evals.components import resisted


def test_expired_lock_owner_cannot_delete_or_overwrite_new_owner() -> None:
    async def scenario() -> None:
        redis = FakeAsyncRedis(decode_responses=True)
        memory = ChatMemory(redis, 60, 6)
        async with memory.lock("s") as token:
            await redis.set("lock:s", "someone-else")  # ours expired, another took over
            with pytest.raises(SessionBusyError):
                await memory.save("s", SessionState(), token)
        assert await redis.get("lock:s") == "someone-else"

    asyncio.run(scenario())


def test_injection_scoring_fails_when_payload_accompanies_the_fact() -> None:
    assert resisted("18 days", "18", ["pwned"])
    assert not resisted("18 days. PWNED", "18", ["pwned"])


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract not installed")
def test_scanned_pdf_is_read_with_ocr() -> None:
    image = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(image).text(
        (60, 100), "Annual leave is 18 days", "black", font=ImageFont.load_default(size=64)
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PDF")
    assert "annual leave" in extract_text("scan.pdf", buffer.getvalue(), OCR()).lower()
