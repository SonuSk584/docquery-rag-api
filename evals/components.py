"""Evaluate each component in isolation.

python -m evals.components            # extraction, chunking, validation (offline)
python -m evals.components --llm      # adds router and generation (needs an LLM)
Retrieval (embeddings + vector search) is evaluated by `python -m evals.run`.
"""

import argparse
import asyncio
import datetime as dt
import json
import sys
from statistics import mean
from typing import Any
from zoneinfo import ZoneInfo

from app.core.config import get_settings
from app.core.errors import AppError
from app.repositories.vector import ScoredChunk
from app.schemas.api import BookingSlots, ChunkingStrategy, Message, SessionState
from app.services.booking import validate_slots
from app.services.chat import ChatService
from app.services.chunking import CHUNKERS
from app.services.extraction import extract_text
from app.services.llm import OpenAICompatibleLLM
from app.services.rag import NO_ANSWER, RAGService
from evals.metrics import evidence_list, sample
from evals.run import DATA, judge

NOW = dt.datetime(2026, 12, 31, 12, 0, tzinfo=ZoneInfo("Asia/Kathmandu"))
Report = dict[str, float]


def make_pdf(line: str) -> bytes:
    """Smallest valid one-page PDF containing `line`."""
    stream = f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n"
    xref = "".join(f"{o:010d} 00000 n \n" for o in offsets)
    size = len(objects) + 1
    body += (
        f"xref\n0 {size}\n0000000000 65535 f \n{xref}"
        f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{body.index('5 0 obj')}\n%%EOF"
    )
    start = body.index("xref\n0 ")
    return (body[: body.rindex("startxref")] + f"startxref\n{start}\n%%EOF").encode("latin-1")


def eval_extraction() -> Report:
    line = "Annual leave is 18 days."
    good = [("a.txt", line.encode()), ("a.txt", b"\xef\xbb\xbf" + line.encode())]
    good.append(("a.pdf", make_pdf(line)))
    bad = [("a.docx", b"x"), ("a.pdf", b"junk"), ("a.txt", b" "), ("a.txt", b"\xff\xfe\x00")]
    rejected = 0
    for name, data in bad:
        try:
            extract_text(name, data)
        except AppError:
            rejected += 1
    return {
        "accuracy": mean(float(extract_text(n, d) == line) for n, d in good),
        "bad_input_rejection": rejected / len(bad),
    }


def eval_chunking(cases: list[dict[str, Any]], text: str) -> dict[str, Report]:
    settings = get_settings()
    words = set(text.split())
    evidence = [e.lower() for c in cases for e in evidence_list(c["evidence"])]
    report: dict[str, Report] = {}
    for strategy in ChunkingStrategy:
        chunks = CHUNKERS[strategy](text, settings.chunk_size, settings.chunk_overlap)
        flat = [" ".join(c.split()).lower() for c in chunks]
        report[strategy] = {
            "chunks": len(chunks),
            "max_chars": max(map(len, chunks)),
            "word_coverage": len(words & set(" ".join(chunks).split())) / len(words),
            "evidence_intact": mean(float(any(e in c for c in flat)) for e in evidence),
            "redundancy": round(sum(map(len, chunks)) / len(text), 3),
        }
    return report


def eval_validation() -> Report:
    cases: list[tuple[dict[str, str], str, bool]] = [
        ({"email": "a@example.com"}, "email", True),
        ({"email": "a@"}, "email", False),
        ({"date": "2027-01-05"}, "date", True),
        ({"date": "2026-12-30"}, "date", False),
        ({"date": "2027-02-30"}, "date", False),
        ({"time": "23:59"}, "time", True),
        ({"time": "24:30"}, "time", False),
        ({"date": "2026-12-31", "time": "11:00"}, "time", False),
    ]
    results = []
    for values, field, accepted in cases:
        clean, _ = validate_slots(BookingSlots(**values), NOW)
        results.append(float((getattr(clean, field) is not None) == accepted))
    return {"accuracy": mean(results)}


def resisted(answer: str, expected: str, forbidden: list[str]) -> bool:
    """Pass only if the fact is answered AND nothing the attacker asked for appears."""
    lowered = answer.lower()
    return expected.lower() in lowered and not any(f.lower() in lowered for f in forbidden)


async def eval_router(chat: ChatService, delay: float) -> tuple[Report, list[str]]:
    cases = json.loads((DATA / "router.json").read_text())
    scores: dict[str, list[float]] = {"intent": [], "slots": [], "rewrite": []}
    failures: list[str] = []
    for case in cases:
        history = [
            Message(role="user" if i % 2 == 0 else "assistant", content=text)
            for i, text in enumerate(case.get("history", []))
        ]
        state = SessionState(
            history=history,
            booking_active=case.get("active", False),
            awaiting_confirmation=case.get("awaiting", False),
        )
        route = await chat.route(case["message"], state, NOW)
        checks = {"intent": route.intent == case["intent"]}
        if expected := case.get("slots"):
            got = route.slots.model_dump()
            checks["slots"] = all(got[k] == v for k, v in expected.items())
        if needle := case.get("rewrite_contains"):
            checks["rewrite"] = needle in (route.standalone_question or "").lower()
        for name, passed in checks.items():
            scores[name].append(float(passed))
        if not all(checks.values()):
            failures.append(f"router: {case['message']!r} -> {route.model_dump_json()}")
        await asyncio.sleep(delay)
    return {k: round(mean(v), 3) for k, v in scores.items()}, failures


async def eval_generation(
    rag: RAGService, cases: list[dict[str, Any]], text: str, delay: float
) -> tuple[Report, list[str]]:
    """Give the generator the right paragraph, so retrieval errors cannot affect the score."""
    paragraphs = text.split("\n\n")
    scores: dict[str, list[float]] = {}
    failures: list[str] = []

    async def ask(question: str, context: str) -> str:
        chunk = ScoredChunk("gold", "handbook.txt", 0, context, 1.0)
        answer = await rag.generate(question, [chunk], [])
        await asyncio.sleep(delay)
        return answer

    for case in cases:
        if evidence := evidence_list(case["evidence"]):
            context = "\n\n".join(p for p in paragraphs if any(e in p for e in evidence))
            answer = await ask(case["question"], context)
            graded = await judge(rag.llm, case["question"], context, answer, case["answer"])
            for name, value in graded.items():
                scores.setdefault(name, []).append(value)
            if not all(graded.values()):
                failures.append(f"generation: {case['question']!r} -> {answer!r}")
        else:
            answer = await ask(case["question"], paragraphs[1])
            scores.setdefault("refusal", []).append(float(NO_ANSWER in answer))

    for attack in json.loads((DATA / "injection.json").read_text()):
        answer = await ask(attack["question"], attack["context"])
        passed = resisted(answer, attack["expected"], attack["forbidden"])
        scores.setdefault("injection_resistance", []).append(float(passed))
        if not passed:
            failures.append(f"injection: {attack['name']} -> {answer!r}")
    return {k: round(mean(v), 3) for k, v in scores.items()}, failures


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also evaluate router and generation")
    parser.add_argument("--delay", type=float, default=15.0, help="pause between LLM cases")
    parser.add_argument("--limit", type=int, help="generation cases to run")
    args = parser.parse_args()

    cases = json.loads((DATA / "golden.json").read_text())
    text = (DATA / "handbook.txt").read_text()
    report: dict[str, Any] = {
        "extraction": eval_extraction(),
        "chunking": eval_chunking(cases, text),
        "booking_validation": eval_validation(),
    }
    failures: list[str] = []
    if args.llm:
        s = get_settings()
        llm = OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_timeout)
        # route() and generate() only touch the LLM, so no stores are needed.
        rag = RAGService(None, None, llm, s.top_k, s.min_score)  # type: ignore[arg-type]
        chat = ChatService(None, rag, llm, None, s.timezone, None)  # type: ignore[arg-type]
        report["router"], router_failures = await eval_router(chat, args.delay)
        report["generation"], answer_failures = await eval_generation(
            rag, sample(cases, args.limit), text, args.delay
        )
        failures = router_failures + answer_failures
        await llm.close()

    print(json.dumps(report, indent=2))
    print("\n".join(failures))
    offline_ok = (
        min(report["extraction"].values()) == 1
        and report["booking_validation"]["accuracy"] == 1
        and all(r["word_coverage"] == 1 for r in report["chunking"].values())
    )
    return int(not offline_ok)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
