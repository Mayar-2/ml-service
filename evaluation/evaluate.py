import argparse
import json
import re
from pathlib import Path

from agent.agent import run_agent


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLDEN_SET = ROOT / "evaluation" / "golden_set.json"
DEFAULT_REPORT = ROOT / "evaluation" / "evaluation_report.json"


def detect_language(text):
    if re.search(r"[\u0600-\u06FF]", text or ""):
        return "ar"
    return "en"


def evaluate_case(case):
    result = {
        "id": case["id"],
        "category": case["category"],
        "checks": {},
        "passed": False
    }

    try:
        actual = run_agent(case["message"])

        result["checks"]["tool_usage"] = (
            actual.tool_used == case["expected_tool"]
        )

        result["checks"]["prediction"] = (
            actual.prediction == case["expected_prediction"]
            and actual.species == case["expected_species"]
        )

        result["checks"]["language"] = (
            detect_language(actual.answer)
            == case["expected_language"]
        )

        result["actual"] = {
            "answer": actual.answer,
            "tool_used": actual.tool_used,
            "prediction": actual.prediction,
            "species": actual.species
        }

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["checks"] = {
            "tool_usage": False,
            "prediction": False,
            "language": False
        }

    total = len(result["checks"])
    passed = sum(result["checks"].values())

    result["score"] = round(passed / total * 100, 2)
    result["passed"] = passed == total

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--golden-set",
        default=str(DEFAULT_GOLDEN_SET)
    )

    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT)
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=80.0
    )

    args = parser.parse_args()

    with open(args.golden_set, encoding="utf-8-sig") as file:
        data = json.load(file)

    cases = data["cases"]

    if not cases:
        raise ValueError("Golden set is empty")

    results = []

    print("=" * 50)
    print("IRIS AGENT GOLDEN-SET EVALUATION")
    print("=" * 50)

    for case in cases:
        print(f"\nRunning {case['id']}...", flush=True)

        result = evaluate_case(case)
        results.append(result)

        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"{case['id']}: {status} "
            f"({result['score']}%)",
            flush=True
        )

        if "error" in result:
            print(result["error"], flush=True)

    total_checks = sum(len(r["checks"]) for r in results)

    passed_checks = sum(
        sum(r["checks"].values()) for r in results
    )

    score = round(passed_checks / total_checks * 100, 2)
    passed_cases = sum(r["passed"] for r in results)

    report = {
        "evaluation_version": "1.0",
        "total_cases": len(results),
        "passed_cases": passed_cases,
        "failed_cases": len(results) - passed_cases,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "overall_score": score,
        "minimum_score": args.min_score,
        "gate_passed": score >= args.min_score,
        "results": results
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print(f"Cases passed: {passed_cases}/{len(results)}")
    print(f"Evaluation score: {score}%")
    print(f"Minimum required: {args.min_score}%")
    print("Evaluation gate:", "PASS" if report["gate_passed"] else "FAIL")
    print(f"Report saved to: {report_path}")
    print("=" * 50)

    if not report["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
