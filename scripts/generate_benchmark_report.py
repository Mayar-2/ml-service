
import json
from pathlib import Path
from html import escape


# Load measured benchmark results
results_dir = Path("results")

data = json.loads(
    (results_dir / "llm_benchmark.json").read_text(
        encoding="utf-8"
    )
)

records = data["detailed_results"]

models = [
    "qwen3:4b-instruct",
    "qwen2.5:3b"
]

html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>LLM Benchmark Report</title>

<style>
body {
    font-family: Arial, sans-serif;
    margin: 35px;
    background: #f5f7fa;
    color: #172033;
}

table {
    width: 100%;
    border-collapse: collapse;
    background: white;
}

th, td {
    border: 1px solid #ccc;
    padding: 16px;
    vertical-align: top;
}

th {
    background: #172033;
    color: white;
}

td {
    width: 50%;
    white-space: pre-wrap;
    line-height: 1.8;
}

h2 {
    margin-top: 35px;
}
</style>
</head>

<body>
<h1>LLM Model Comparison</h1>
<p>Iris Classification AI Agent</p>
"""

question_ids = sorted({
    record["id"] for record in records
})

for question_id in question_ids:

    question_records = [
        record for record in records
        if record["id"] == question_id
    ]

    question = question_records[0]

    html += (
        f"<h2>{escape(question['category'])}</h2>"
        f"<p dir='auto'>{escape(question['prompt'])}</p>"
    )

    html += "<table><tr>"

    for model in models:
        html += f"<th>{escape(model)}</th>"

    html += "</tr><tr>"

    for model in models:

        record = next(
            item for item in question_records
            if item["model"] == model
        )

        answer = escape(record["answer"] or "")

        html += f"""
        <td>
        <div dir="auto">{answer}</div>
        <hr>
        Latency: {record['latency_seconds']} seconds
        <br>
        Total tokens: {record['total_tokens']}
        </td>
        """

    html += "</tr></table>"

html += "</body></html>"

output = results_dir / "llm_quality_report.html"

output.write_text(html, encoding="utf-8")

print("Report generated:", output)
