
import json
import time
import statistics
from pathlib import Path

import httpx


LLM_URL = "http://127.0.0.1:8001/v1/chat/completions"

MODELS = [
    "qwen3:4b",
    "qwen2.5:3b"
]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MAX_TOKENS = 768
TIMEOUT = 300.0

QUESTIONS = [
    {
        "id": 1,
        "category": "English Quality",
        "prompt": "What is machine learning? Answer in two sentences."
    },
    {
        "id": 2,
        "category": "Technical Knowledge",
        "prompt": "Name the four numerical features in the Iris dataset."
    },
    {
        "id": 3,
        "category": "Reasoning",
        "prompt": "What is the difference between classification and regression? Give one example of each."
    },
    {
        "id": 4,
        "category": "Arabic Ability",
        "prompt": "اشرح مفهوم التعلم الآلي باللغة العربية في جملتين."
    },
    {
        "id": 5,
        "category": "Arabic Technical Knowledge",
        "prompt": "ما الفرق بين التصنيف والانحدار في التعلم الآلي؟ أجب باللغة العربية."
    }
]


def query_model(model, prompt):
    """Send a benchmark request and capture response metadata."""

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False
    }

    start = time.perf_counter()

    response = httpx.post(
        LLM_URL,
        json=payload,
        timeout=TIMEOUT
    )

    latency = time.perf_counter() - start
    response.raise_for_status()

    data = response.json()
    choices = data.get("choices") or []

    if not choices:
        raise ValueError(f"No choices returned by {model}")

    choice = choices[0]
    message = choice.get("message") or {}
    answer = message.get("content") or ""
    usage = data.get("usage") or {}

    return {
        "answer": answer,
        "latency_seconds": round(latency, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "empty_response": not bool(answer.strip())
    }


def main():
    results = []
    summaries = []

    for model in MODELS:
        print("\n" + "=" * 60)
        print("MODEL:", model)
        print("=" * 60)

        print("Warming up model...")
        query_model(model, "Reply with OK.")

        model_results = []

        for question in QUESTIONS:
            print("\nCategory:", question["category"])

            result = query_model(model, question["prompt"])

            record = {
                "model": model,
                **question,
                **result
            }

            results.append(record)
            model_results.append(record)

            print("Answer:", result["answer"])
            print("Latency:", result["latency_seconds"])
            print("Tokens:", result["total_tokens"])
            print("Finish:", result["finish_reason"])

        successful = sum(
            not item["empty_response"]
            for item in model_results
        )

        latencies = [
            item["latency_seconds"] for item in model_results
        ]

        tokens = [
            item["total_tokens"]
            for item in model_results
            if item["total_tokens"] is not None
        ]

        summaries.append({
            "model": model,
            "questions": len(model_results),
            "successful_responses": successful,
            "empty_responses": len(model_results) - successful,
            "response_success_rate": round(
                successful / len(model_results) * 100, 2
            ),
            "average_latency_seconds": round(
                statistics.mean(latencies), 3
            ),
            "median_latency_seconds": round(
                statistics.median(latencies), 3
            ),
            "average_total_tokens": round(
                statistics.mean(tokens), 2
            ) if tokens else None
        })

    output = {
        "benchmark_version": "2.1",
        "max_tokens": MAX_TOKENS,
        "thinking_control": "Not explicitly disabled or verified",
        "summary": summaries,
        "detailed_results": results
    }

    output_file = RESULTS_DIR / "llm_benchmark.json"

    output_file.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nFINAL BENCHMARK SUMMARY")

    for summary in summaries:
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
