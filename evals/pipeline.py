"""End-to-end evaluation over HTTP against a running stack (use a clean one).

python -m evals.pipeline --base-url http://localhost:8000
"""

import argparse
import json
import os
import sys
import time
import uuid
from statistics import median, quantiles
from typing import Any

import httpx

from evals.run import DATA


def check(turn: dict[str, Any], body: dict[str, Any]) -> list[str]:
    """Return the names of the expectations that this response failed."""
    answer = body["answer"].lower().replace("’", "'")
    booking = body.get("booking")
    failed: list[str] = []
    if "intent" in turn and body["intent"] != turn["intent"]:
        failed.append("intent")
    if "contains" in turn and turn["contains"].lower() not in answer:
        failed.append("contains")
    words = set(answer.replace(",", " ").replace(".", " ").split())
    if "contains_any" in turn and not words & set(turn["contains_any"]):
        failed.append("contains_any")
    if "source" in turn and turn["source"] not in [s["filename"] for s in body["sources"]]:
        failed.append("source")
    if "booked" in turn and (booking is not None) != turn["booked"]:
        failed.append("booked")
    if "booking" in turn and any((booking or {}).get(k) != v for k, v in turn["booking"].items()):
        failed.append("booking")
    return failed


def run(
    client: httpx.Client, scenarios: list[dict[str, Any]], strategy: str, delay: float
) -> dict[str, Any]:
    with (DATA / "handbook.txt").open("rb") as handle:
        client.post(
            "/api/v1/documents",
            files={"file": ("handbook.txt", handle)},
            data={"strategy": strategy},
        ).raise_for_status()

    passed_turns, total_turns, passed_scenarios = 0, 0, 0
    latencies: list[float] = []
    failures: list[str] = []
    for scenario in scenarios:
        session_id = f"eval-{uuid.uuid4().hex}"
        scenario_ok = True
        for number, turn in enumerate(scenario["turns"], start=1):
            total_turns += 1
            started = time.perf_counter()
            response = client.post(
                "/api/v1/chat", json={"session_id": session_id, "message": turn["message"]}
            )
            latencies.append(time.perf_counter() - started)
            if response.status_code == 200:
                body = response.json()
                failed = check(turn, body)
                detail = body["answer"]
            else:
                failed, detail = [f"http_{response.status_code}"], response.text
            if failed:
                scenario_ok = False
                failures.append(f"{scenario['name']} turn {number} {failed}: {detail}")
            else:
                passed_turns += 1
            time.sleep(delay)
        passed_scenarios += scenario_ok

    p95 = quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else latencies[0]
    return {
        "scenario_pass_rate": round(passed_scenarios / len(scenarios), 3),
        "turn_pass_rate": round(passed_turns / total_turns, 3),
        "latency_p50_s": round(median(latencies), 3),
        "latency_p95_s": round(p95, 3),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--strategy", default="recursive", choices=["fixed", "recursive"])
    parser.add_argument("--delay", type=float, default=15.0, help="pause between turns")
    parser.add_argument("--min-pass-rate", type=float, default=0.8)
    args = parser.parse_args()

    key = os.getenv("API_KEY")
    headers = {"X-API-Key": key} if key else {}
    scenarios = json.loads((DATA / "scenarios.json").read_text())
    with httpx.Client(base_url=args.base_url, headers=headers, timeout=180) as client:
        report = run(client, scenarios, args.strategy, args.delay)
    print(json.dumps(report, indent=2))
    return int(report["turn_pass_rate"] < args.min_pass_rate)


if __name__ == "__main__":
    sys.exit(main())
