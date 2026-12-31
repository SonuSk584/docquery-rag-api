"""Compare chunking strategies on a golden set.

Retrieval only (free, offline):   python -m evals.run
Plus LLM-judged answer quality:   python -m evals.run --generate
"""

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from statistics import mean

from qdrant_client import AsyncQdrantClient

from app.core.config import get_settings
from app.repositories.vector import VectorStore
from app.schemas.api import ChunkingStrategy, Message
from app.services.chunking import CHUNKERS
from app.services.embedding import FastEmbedder
from app.services.llm import LLM, OpenAICompatibleLLM, parse_json
from app.services.rag import NO_ANSWER, RAGService
from evals.metrics import (
    evidence_list,
    hit_rate,
    precision,
    recall,
    reciprocal_rank,
    sample,
)

DATA = Path(__file__).parent / "data"
JUDGE_PROMPT = """Grade a RAG answer. Reply with JSON only: {"faithful": 0 or 1, "correct": 0 or 1}
faithful: every claim in ANSWER is supported by CONTEXT.
correct: ANSWER agrees with REFERENCE."""


async def judge(llm: LLM, question: str, context: str, answer: str, ref: str) -> dict[str, int]:
    content = f"QUESTION: {question}\nCONTEXT: {context}\nREFERENCE: {ref}\nANSWER: {answer}"
    raw = await llm.complete(
        [Message(role="system", content=JUDGE_PROMPT), Message(role="user", content=content)],
        json_mode=True,
    )
    scores = parse_json(raw)
    return {key: int(scores[key]) for key in ("faithful", "correct")}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="also evaluate answers")
    parser.add_argument("--delay", type=float, default=15.0, help="seconds between questions")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategy", choices=list(ChunkingStrategy), help="only one strategy")
    parser.add_argument("--limit", type=int, help="use N cases, spread across the set")
    args = parser.parse_args()

    settings = get_settings()
    cases = json.loads((DATA / "golden.json").read_text())
    text = (DATA / "handbook.txt").read_text()
    cases = sample(cases, args.limit)
    embedder = FastEmbedder(settings.embedding_model)
    llm = OpenAICompatibleLLM(
        settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout
    )
    report: dict[str, dict[str, float]] = {}

    for strategy in [ChunkingStrategy(args.strategy)] if args.strategy else ChunkingStrategy:
        store = VectorStore(AsyncQdrantClient(":memory:"), "eval", settings.embedding_dim)
        await store.ensure_collection()
        chunks = CHUNKERS[strategy](text, settings.chunk_size, settings.chunk_overlap)
        vectors = await embedder.embed_documents(chunks)
        await store.upsert("public", str(uuid.uuid4()), "handbook.txt", chunks, vectors)
        rag = RAGService(store, embedder, llm, args.top_k, settings.min_score)

        scores: dict[str, list[float]] = {}
        for case in cases:
            found = await rag.retrieve(case["question"])
            if evidence := evidence_list(case["evidence"]):
                texts = [c.text for c in found]
                flags = [any(recall([e], [t]) for e in evidence) for t in texts]
                scores.setdefault("recall", []).append(recall(evidence, texts))
                for name, fn in (
                    ("hit_rate", hit_rate),
                    ("mrr", reciprocal_rank),
                    ("precision", precision),
                ):
                    scores.setdefault(name, []).append(fn(flags))
            if args.generate:
                answer = await rag.generate(case["question"], found, [])
                if evidence:
                    context = "\n".join(c.text for c in found)
                    graded = await judge(llm, case["question"], context, answer, case["answer"])
                    for name, value in graded.items():
                        scores.setdefault(name, []).append(value)
                else:
                    scores.setdefault("refusal_accuracy", []).append(float(NO_ANSWER in answer))
                await asyncio.sleep(args.delay)

        report[strategy] = {name: round(mean(v), 3) for name, v in scores.items()}
        report[strategy]["chunks"] = len(chunks)
        await store.close()

    await llm.close()
    print(json.dumps(report, indent=2))  # redirect to a file to keep it
    return int(any(r["hit_rate"] < args.min_hit_rate for r in report.values()))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
