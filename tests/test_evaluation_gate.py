import json
from pathlib import Path

import evaluation.evaluate as evaluator
from agent.schemas import AgentResponse


ROOT = Path(__file__).resolve().parents[1]


def load_golden_set():
    path = ROOT / "evaluation" / "golden_set.json"
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)["cases"]


def make_response(case):
    is_arabic = case["expected_language"] == "ar"

    return AgentResponse(
        answer="تم التصنيف بنجاح" if is_arabic else "Classification completed",
        tool_used=case["expected_tool"],
        prediction=case["expected_prediction"],
        species=case["expected_species"],
    )


def test_all_golden_cases_pass_with_expected_outputs(monkeypatch):
    cases = load_golden_set()

    assert len(cases) >= 6

    for case in cases:
        expected = make_response(case)

        monkeypatch.setattr(
            evaluator,
            "run_agent",
            lambda message, response=expected: response,
        )

        result = evaluator.evaluate_case(case)

        assert result["passed"], f"Golden case failed: {case['id']}"
        assert result["score"] == 100.0


def test_evaluation_detects_incorrect_prediction(monkeypatch):
    cases = load_golden_set()
    case = next(c for c in cases if c["id"] == "GS01")

    wrong_response = AgentResponse(
        answer="Classification completed",
        tool_used=True,
        prediction=1,
        species="Iris Versicolor",
    )

    monkeypatch.setattr(
        evaluator,
        "run_agent",
        lambda message: wrong_response,
    )

    result = evaluator.evaluate_case(case)

    assert result["passed"] is False
    assert result["checks"]["prediction"] is False
    assert result["score"] < 80
