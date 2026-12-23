
import json
import time
import statistics
from pathlib import Path

import httpx


LLM_URL = "http://127.0.0.1:8001/v1/chat/completions"

MODELS = [
    "qwen3:4b-instruct",
    "qwen2.5:3b"
]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Identical questions for both models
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
    """Send an identical request to the selected model."""

    start = time.perf_counter()

    response = httpx.post(
        LLM_URL,
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0,
            "max_tokens": 256,
            "stream": False
        },
        timeout=180.0
    )

    response.raise_for_status()

    latency = time.perf_counter() - start
    data = response.json()
    usage = data.get("usage") or {}

    return {
        "answer": data["choices"][0]["message"].get("content"),
        "latency_seconds": round(latency, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens")
    }


def main():
    results = []
    summaries = []

    for model in MODELS:

        print("\n" + "=" * 60)
        print("MODEL:", model)
        print("=" * 60)

        # Warm-up request excluded from benchmark
        print("Warming up model...")
        query_model(model, "Reply with OK.")

        model_results = []

        for question in QUESTIONS:

            print("\nCategory:", question["category"])
            print("Question:", question["prompt"])

            result = query_model(
                model,
                question["prompt"]
            )

            record = {
                "model": model,
                **question,
                **result
            }

            results.append(record)
            model_results.append(record)

            print("Answer:", result["answer"])
            print("Latency:", result["latency_seconds"], "seconds")
            print("Total tokens:", result["total_tokens"])

        latencies = [
            item["latency_seconds"]
            for item in model_results
        ]

        tokens = [
            item["total_tokens"]
            for item in model_results
            if item["total_tokens"] is not None
        ]

        summary = {
            "model": model,
            "questions": len(model_results),
            "average_latency_seconds": round(
                statistics.mean(latencies), 3
            ),
            "median_latency_seconds": round(
                statistics.median(latencies), 3
            ),
            "average_total_tokens": round(
                statistics.mean(tokens), 2
            ) if tokens else None
        }

        summaries.append(summary)

    # Save detailed benchmark results
    output = {
        "summary": summaries,
        "detailed_results": results
    }

    output_file = RESULTS_DIR / "llm_benchmark.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 60)

    for summary in summaries:
        print(json.dumps(summary, indent=2))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
