
import json
from pathlib import Path
from html import escape

RESULTS_DIR = Path("results")
INPUT_FILE = RESULTS_DIR / "llm_benchmark.json"
OUTPUT_FILE = RESULTS_DIR / "llm_quality_report.html"


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return "\n".join(
        line.rstrip() for line in value.strip().splitlines()
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    summaries = data["summary"]
    records = data["detailed_results"]

    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>LLM Model Comparison</title>
<style>
body {font-family:Arial,sans-serif;margin:35px;background:#f5f7fa;color:#172033}
table {width:100%;border-collapse:collapse;background:white;margin:20px 0}
th,td {border:1px solid #ccc;padding:14px;vertical-align:top}
th {background:#172033;color:white}
td {white-space:pre-wrap;line-height:1.7}
.success {color:#15803d;font-weight:bold}
.warning {color:#b45309;font-weight:bold}
</style>
</head>
<body>
<h1>LLM Model Comparison</h1>
<p>Iris Classification AI Agent</p>
<h2>Benchmark Summary</h2>
<table>
<tr><th>Metric</th>"""

    for item in summaries:
        html += f"<th>{escape(item['model'])}</th>"

    html += "</tr>"

    metrics = [
        ("Questions", "questions"),
        ("Successful responses", "successful_responses"),
        ("Empty responses", "empty_responses"),
        ("Success rate (%)", "response_success_rate"),
        ("Average latency (seconds)", "average_latency_seconds"),
        ("Median latency (seconds)", "median_latency_seconds"),
        ("Average tokens", "average_total_tokens"),
    ]

    for label, key in metrics:
        html += f"<tr><td>{escape(label)}</td>"
        for item in summaries:
            html += f"<td>{escape(str(item.get(key, 'N/A')))}</td>"
        html += "</tr>"

    html += """</table>
<h2>Detailed Results</h2>
<p>PASS indicates a non-empty response, not independently verified factual correctness.</p>
"""

    question_ids = sorted({r["id"] for r in records})

    for qid in question_ids:
        question_records = [r for r in records if r["id"] == qid]
        question = question_records[0]

        html += f"<h3>{escape(question['category'])}</h3>"
        html += f"<p dir='auto'>{escape(clean_text(question['prompt']))}</p>"
        html += """<table>
<tr><th>Model</th><th>Answer</th><th>Latency</th>
<th>Tokens</th><th>Status</th></tr>"""

        for model in summaries:
            name = model["model"]
            record = next(
                (r for r in question_records if r["model"] == name),
                None
            )

            if record is None:
                continue

            answer = clean_text(record.get("answer"))
            passed = bool(answer)
            status = "PASS" if passed else "FAIL"

            answer_html = (
                f'<div dir="auto">{escape(answer)}</div>'
                if passed
                else '<span class="warning">Empty response</span>'
            )

            html += f"""
<tr>
<td>{escape(name)}</td>
<td>{answer_html}</td>
<td>{record.get('latency_seconds', 'N/A')} seconds</td>
<td>{record.get('total_tokens', 'N/A')}</td>
<td class="{'success' if passed else 'warning'}">{status}</td>
</tr>"""

        html += "</table>"

    html += """
<h2>Conclusion</h2>
<p>Qwen2.5 3B achieved a 100% non-empty response rate,
while Qwen3 4B achieved 60% in this five-question benchmark.</p>
<p>Qwen2.5 3B is selected as the primary deployment model.
Response success does not independently establish factual accuracy.
Results are specific to the tested hardware and configuration.</p>
</body>
</html>
"""

    OUTPUT_FILE.write_text(html, encoding="utf-8")
    print("Report generated:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
