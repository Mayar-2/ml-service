\# FinOps and LLM Cost Analysis



\## 1. Objective



Measure LLM token consumption, request latency,

estimated inference cost, and resource efficiency.



\## 2. Monitoring



The LLM Gateway exposes Prometheus metrics:



\- llm\_requests\_total

\- llm\_prompt\_tokens\_total

\- llm\_generation\_tokens\_total

\- llm\_request\_latency\_seconds



Metrics endpoint:



http://localhost:8001/metrics



\## 3. Unit Cost



Cost per request is calculated as:



(prompt\_tokens \* prompt\_price

\+ completion\_tokens \* completion\_price) / 1,000,000



The selected deployment uses local Ollama inference.



External API inference cost: $0.



This excludes electricity, hardware depreciation,

and local infrastructure costs.



\## 4. Model Optimization Benchmark



Benchmark configuration:

\- 5 identical questions per model.

\- English and Arabic prompts.

\- Local Ollama inference.

\- Same hardware and test environment.



| Metric | Qwen3 4B | Qwen2.5 3B |

|---|---:|---:|

| Average latency | 51.236 s | 16.383 s |

| Average tokens | 686.6 | 193.4 |

| Successful responses | 3/5 | 5/5 |

| Response success rate | 60% | 100% |

| Empty responses | 2 | 0 |



Qwen2.5 3B reduced average latency by approximately 68.0%.



It also achieved a higher response success rate and lower

average token consumption in this benchmark.



Qwen2.5 3B was selected as the primary deployment model.



Note: Response success measures non-empty generation,

not independently verified factual correctness.



\## 5. Cost Monitoring



Run:



python scripts/cost\_report.py



The script collects live gateway metrics and generates:



results/cost\_report.json



It reports:



\- Total requests

\- Prompt tokens

\- Completion tokens

\- Total tokens

\- Average tokens per request

\- Average latency

\- Estimated external API cost

\- Estimated cost per request



\## 6. Cost Optimization Decision



Qwen2.5 3B was selected as the primary deployment model.



Reasons:

\- 100% response success in the five-question benchmark.

\- Lower average latency than Qwen3 4B.

\- Lower average token consumption.

\- No empty responses in the evaluated questions.

\- Local inference without external API charges.



Qwen3 4B remains available as an experimental comparison model.





\## 7. Limitations



\- Benchmark results are based on five questions.

\- Results depend on hardware and model configuration.

\- Zero external API cost does not mean zero operating cost.

\- Electricity consumption was not directly measured.

\- Gateway counters reset when the gateway restarts.

\- Historical benchmark results are separate from live gateway metrics.





\## 8. Actual Runtime Measurement



A live measurement was collected from the running

LLM Gateway.



| Metric | Qwen3 4B | Qwen2.5 3B |

|---|---:|---:|

| Average latency | 107.653 s | 16.063 s |

| Average tokens | 654.6 | 194.6 |

| Successful responses | 3/5 | 5/5 |

| Response success rate | 60% | 100% |

| Empty responses | 2 | 0 |



Qwen2.5 3B reduced average latency by approximately 85.1%.



Qwen2.5 3B achieved a higher response success rate

and lower average token consumption.



Qwen2.5 3B was selected as the primary deployment model.



Note: Qwen3 thinking control was not explicitly verified.

Therefore, latency and token comparisons should be interpreted

within the tested configuration.



\## 9. Conclusion



The project provides token monitoring, latency

measurement, unit-cost estimation, and model

efficiency comparison.



The selected model improves response latency while

maintaining the observed evaluation quality.



Further energy and hardware measurements are needed

for a complete infrastructure cost analysis.
