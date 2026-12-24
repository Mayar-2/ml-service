import os
import time

import httpx


AGENT_URL = os.getenv(
    "AGENT_URL",
    "http://127.0.0.1:8002/agent"
)

# End-to-end test cases
TEST_CASES = [
    {
        "name": "Setosa Classification",
        "message": "Classify an Iris flower: 5.1, 3.5, 1.4, 0.2 cm.",
        "expected_tool": True,
        "expected_prediction": 0
    },
    {
        "name": "Versicolor Classification",
        "message": "Classify an Iris flower: 7.0, 3.2, 4.7, 1.4 cm.",
        "expected_tool": True,
        "expected_prediction": 1
    },
    {
        "name": "Virginica Classification",
        "message": "Classify an Iris flower: 6.3, 3.3, 6.0, 2.5 cm.",
        "expected_tool": True,
        "expected_prediction": 2
    },
    {
        "name": "Arabic Classification",
        "message": "صنف زهرة السوسن بالقياسات التالية: 5.1، 3.5، 1.4، 0.2 سم.",
        "expected_tool": True,
        "expected_prediction": 0
    },
    {
        "name": "Missing Features",
        "message": "Classify an Iris flower with measurements 5.1 and 3.5.",
        "expected_tool": False,
        "expected_prediction": None
    },
    {
        "name": "General Question",
        "message": "What is the Iris dataset?",
        "expected_tool": False,
        "expected_prediction": None
    }
]


def main():
    passed = 0

    for case in TEST_CASES:
        print("\n" + "=" * 60)
        print("Test:", case["name"])

        start = time.perf_counter()

        try:
            response = httpx.post(
                AGENT_URL,
                json={"message": case["message"]},
                timeout=400.0
            )

            response.raise_for_status()
            result = response.json()

            latency = time.perf_counter() - start

            success = (
                result["tool_used"] == case["expected_tool"]
                and result["prediction"] == case["expected_prediction"]
                and bool(result["answer"].strip())
            )

            if success:
                passed += 1

            print("Answer:", result["answer"])
            print("Tool used:", result["tool_used"])
            print("Prediction:", result["prediction"])
            print("Species:", result["species"])
            print(f"Latency: {latency:.2f} seconds")
            print("Status:", "PASS" if success else "FAIL")

        except (httpx.HTTPError, ValueError, KeyError) as error:
            print("Status: FAIL")
            print("Error:", error)

    print("\n" + "=" * 60)
    print(f"Passed: {passed}/{len(TEST_CASES)}")
    print(f"Success rate: {passed / len(TEST_CASES):.2%}")

    if passed != len(TEST_CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
