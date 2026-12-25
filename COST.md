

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



Recorded benchmark results:



| Metric | Qwen3 4B | Qwen2.5 3B |

|---|---:|---:|

| Average latency | 7.752 s | 1.982 s |

| Average tokens | 167 | 196 |

| Agent success | 100% | 100% |



Qwen2.5 3B reduced average latency by 74.43%.



However, average token consumption increased by

approximately 17.37%.



The optimization therefore improves inference

response time and resource availability, but does

not demonstrate a reduction in token consumption.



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



Qwen2.5 3B was selected instead of Qwen3 4B.



The decision was based on:

\- Lower measured response latency.

\- Same observed agent evaluation success rate.

\- Same manual overall quality score.

\- Local inference without external API charges.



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



| Metric | Observed Value |

|---|---:|

| Gateway requests | 46 |

| Prompt tokens | 16,573 |

| Completion tokens | 2,029 |

| Total tokens | 18,602 |

| Average tokens/request | 404.39 |

| Average latency | 3.782 seconds |

| External API cost | $0.00 |



These measurements represent the gateway counters

at the time of collection.



They are a runtime snapshot, not a complete

per-user-request cost measurement.



The deployment uses local Ollama inference.

Hardware and electricity costs are excluded.





\## 9. Conclusion



The project provides token monitoring, latency

measurement, unit-cost estimation, and model

efficiency comparison.



The selected model improves response latency while

maintaining the observed evaluation quality.



Further energy and hardware measurements are needed

for a complete infrastructure cost analysis.
