
# LLM Model Selection Memo

## 1. Objective

Select an efficient local LLM for the Iris Classification
AI Agent that integrates with the existing Part 1
machine learning prediction service through tool calling.

## 2. Experimental Environment

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)
- Environment: Ubuntu WSL
- Serving framework: Ollama
- Deployment: Docker Compose
- Interface: OpenAI-compatible LLM Gateway
- Temperature: 0
- Maximum benchmark output tokens: 256

## 3. Candidate Models

- qwen3:4b-instruct
- qwen2.5:3b

Both models were evaluated using identical benchmark
questions and six end-to-end agent test cases.

## 4. Benchmark Results

| Metric | Qwen3 4B | Qwen2.5 3B |
|---|---:|---:|
| Average latency (s) | 7.752 | 1.982 |
| Median latency (s) | 4.501 | 1.442 |
| Average total tokens | 167 | 196 |
| Agent tests passed | 6/6 | 6/6 |
| Agent test success rate | 100% | 100% |
| Manual quality score | 23/25 | 23/25 |
| Arabic quality score | 9/10 | 8/10 |

## 5. Quality Evaluation

Each benchmark answer was manually assessed on a
five-point scale based on correctness, completeness,
clarity and instruction following.

| Category | Qwen3 4B | Qwen2.5 3B |
|---|---:|---:|
| English quality | 5 | 5 |
| Technical knowledge | 5 | 5 |
| Reasoning | 4 | 5 |
| Arabic ability | 5 | 4 |
| Arabic technical knowledge | 4 | 4 |
| Total | 23 | 23 |

Both models demonstrated acceptable English and Arabic
capabilities for the project.

Some responses were incomplete, potentially due to
the configured generation token limit.

## 6. Tool Calling Evaluation

Both models successfully passed the following tests:

- Setosa classification
- Versicolor classification
- Virginica classification
- Arabic classification request
- Missing feature handling
- General question without tool execution

The agent uses the existing Part 1 /predict endpoint
rather than generating classification results itself.

## 7. Cost and Efficiency

Both models are served locally using Ollama.

External inference API cost: $0 per request.

Qwen2.5 reduced average benchmark latency by 74.43%
and achieved approximately 3.91x lower response time
relative to Qwen3.

However, Qwen2.5 consumed more tokens on average.

Electricity and hardware costs are separate from API
costs. Actual energy savings cannot be inferred from
latency alone.

The detailed operational cost analysis is documented
separately in COST.md by the team.

## 8. Licensing

- Qwen3-4B-Instruct-2507: Apache License 2.0.
- Qwen2.5-3B-Instruct: Qwen Research License.

Qwen2.5 is selected for this academic project,
subject to its license conditions.

Commercial deployment would require a separate
license review.

Official model references:

- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

## 9. Data Residency

Inference is performed locally through Ollama.

User prompts and prediction requests are processed
within the local project environment without using
an external cloud LLM inference API.

## 10. Final Decision

Selected model: qwen2.5:3b.

The selected model achieved the same observed agent
test success rate and overall manual quality score
while providing substantially lower average latency.

The accepted trade-offs are slightly lower Arabic
quality, higher token consumption and more restrictive
licensing.

## 11. Limitations

The benchmark contains five general questions and
six agent test cases.

These results are specific to the tested hardware,
configuration and workload. They do not establish
general model superiority.

## 12. Reproducibility and Evidence

- scripts/benchmark_llms.py
- scripts/test_agent_live.py
- scripts/generate_benchmark_report.py
- results/llm_benchmark.json
- results/llm_benchmark.txt
- results/llm_quality_report.html
- results/agent_live_tests.txt
- results/qwen25_agent_tests.txt
