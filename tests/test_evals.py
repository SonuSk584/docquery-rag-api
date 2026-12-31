import json

from evals.components import eval_extraction, eval_validation
from evals.metrics import evidence_list
from evals.pipeline import check
from evals.run import DATA


def test_offline_component_evals_pass() -> None:
    assert set(eval_extraction().values()) == {1}
    assert eval_validation() == {"accuracy": 1}


def test_pipeline_checks_flag_failures() -> None:
    body = {"answer": "No, it does not.", "intent": "question", "sources": [], "booking": None}
    assert check({"contains_any": ["no"], "booked": False}, body) == []
    assert check({"source": "a.txt", "booked": True}, body) == ["source", "booked"]


def test_golden_evidence_exists_in_handbook() -> None:
    text = (DATA / "handbook.txt").read_text()
    for case in json.loads((DATA / "golden.json").read_text()):
        for evidence in evidence_list(case["evidence"]):
            assert evidence in text, f"{case['question']}: {evidence}"
