
import argparse
import json
import re
import urllib.request
from pathlib import Path


def read_metrics(url):
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


def metric_total(metrics, metric_name):
    total = 0.0

    pattern = rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$"

    for line in metrics.splitlines():
        match = re.match(pattern, line)
        if match:
            total += float(match.group(1))

    return total


def build_report(metrics, prompt_price, completion_price):
    requests = metric_total(metrics, "llm_requests_total")
    prompt_tokens = metric_total(metrics, "llm_prompt_tokens_total")
    completion_tokens = metric_total(metrics, "llm_generation_tokens_total")

    latency_sum = metric_total(metrics, "llm_request_latency_seconds_sum")
    latency_count = metric_total(metrics, "llm_request_latency_seconds_count")

    total_tokens = prompt_tokens + completion_tokens

    api_cost = (
        prompt_tokens * prompt_price
        + completion_tokens * completion_price
    ) / 1_000_000

    return {
        "requests": int(requests),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
        "average_tokens_per_request": (
            round(total_tokens / requests, 2) if requests else 0
        ),
        "average_latency_seconds": (
            round(latency_sum / latency_count, 3)
            if latency_count else 0
        ),
        "estimated_external_api_cost_usd": round(api_cost, 8),
        "estimated_cost_per_request_usd": (
            round(api_cost / requests, 8) if requests else 0
        ),
        "pricing_note": "Zero pricing means local inference, not zero hardware cost."
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://localhost:8001/metrics"
    )
    parser.add_argument(
        "--prompt-price",
        type=float,
        default=0.0,
        help="Price per 1 million prompt tokens"
    )
    parser.add_argument(
        "--completion-price",
        type=float,
        default=0.0,
        help="Price per 1 million completion tokens"
    )
    parser.add_argument(
        "--output",
        default="results/cost_report.json"
    )

    args = parser.parse_args()

    metrics = read_metrics(args.url)

    report = build_report(
        metrics,
        args.prompt_price,
        args.completion_price
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
