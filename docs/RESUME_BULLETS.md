# InferenceGate: Portfolio & Resume Achievement Statements

The following bullet points are strictly derived from verified implementation details and empirical measurements obtained on the Apple Silicon M5 test platform.

---

## Targeted for: Machine Learning Infrastructure / AI Systems Engineer

- **Architected and implemented InferenceGate**, an adaptive, constraint-aware LLM routing and serving platform in **Go** and **Python (Apple MLX Metal GPU)**, reducing external LLM API expenditure by **86.3%** while retaining **86.4%** of frontier model quality across 35 held-out multi-task benchmarks.
- **Engineered an original constrained optimization routing algorithm** that balances predicted task quality, financial budget ($B_{\text{max}}$), p95 latency targets, and unified memory footprint, achieving a **0.0% SLA violation rate** compared to 100% violations for a naive "Always Strongest" frontier baseline.
- **Trained and calibrated supervised ML predictors** for task categorization and model success prediction, employing Platt scaling to achieve an **Expected Calibration Error (ECE) of 0.0612** (an **85% error reduction** over baseline heuristics) and a **Brier score of 0.2131**.
- **Developed a gradient-boosted latency regression model** predicting Time-to-First-Token (TTFT) and end-to-end execution duration with an **$R^2$ score of 0.9696** and **15.32 ms MAE**, factoring in model residency (cold vs warm), input tokens, and active scheduler queue depths.
- **Engineered an OpenAI-compatible API Gateway in Go 1.23**, supporting chunked Server-Sent Events (SSE) token streaming, thread-safe token bucket rate limiting, automated circuit breaking with zero-downtime local fallback, and an **Earliest Deadline First (EDF) min-heap priority scheduler** that reduced queued deadline drops by **75%**.
- **Designed memory-aware admission control for Apple Silicon unified memory**, monitoring Metal GPU buffer allocations and enforcing a 1,024 MB safety headroom to eliminate macOS compressed swap thrashing during heavy concurrency workloads ($C=4$).
- **Authored an automated, reproducible benchmark suite** executing 9 empirical experiments, logging over 1,500 telemetry observations in CSV/JSON, and rendering publication-grade Pareto frontiers, quantization comparisons, and ablation studies.

---

## Targeted for: Distributed Systems / Full-Stack Engineer

- **Built a high-performance Go reverse proxy and streaming gateway** processing concurrent LLM requests via goroutines and bounded worker channels, achieving sub-millisecond dispatch overhead and full SSE compliance.
- **Constructed a real-time responsive observability dashboard** with Next.js/Tailwind CSS and Chart.js, featuring an interactive routing playground, live Metal GPU memory telemetry, and real-time request audit trails with SHA-256 prompt redaction.
- **Implemented zero-downtime fault tolerance** utilizing a 3-strike circuit breaker with automated failover from degrading cloud providers to hardware-accelerated local MLX instances.
