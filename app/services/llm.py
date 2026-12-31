"""Minimal client for OpenAI-compatible chat completion APIs."""

import asyncio
import json
from typing import Any, Protocol

import httpx

from app.core.errors import LLMError
from app.schemas.api import Message


class LLM(Protocol):
    async def complete(self, messages: list[Message], *, json_mode: bool = False) -> str: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout)
        self._model = model

    async def complete(self, messages: list[Message], *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [m.model_dump() for m in messages],
            "temperature": 0,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        for attempt in range(3):
            try:
                response = await self._client.post("/chat/completions", json=body)
                if response.status_code == 429 or response.status_code >= 500:
                    wait = float(response.headers.get("retry-after", 2**attempt))
                    if attempt < 2 and wait <= 30:
                        await asyncio.sleep(wait)
                        continue
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                if not content:
                    raise LLMError("The language model returned an empty reply.")
                return str(content)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                raise LLMError("The language model request failed.") from exc
        raise LLMError("The language model request failed.")

    async def close(self) -> None:
        await self._client.aclose()


def parse_json(raw: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    result: dict[str, Any] = json.loads(raw[start : end + 1])
    return result
