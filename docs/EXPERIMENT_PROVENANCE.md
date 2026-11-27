# InferenceGate: Experiment Provenance & Audit Ledger

This document provides a strict, transparent audit of all metrics, benchmarks, and experimental claims in the InferenceGate project, categorizing every reported value by its empirical provenance.

---

## 1. Provenance Taxonomy

Every metric in the project is classified into one of six categories:
1. **Actual Native MLX Inference**: Directly measured from executing model weights on Apple Silicon Metal GPU via MLX / MLX-LM.
2. **Actual Measured Telemetry**: Hardware counters, memory allocations, or timing captured from macOS kernel (`psutil`, `mx.get_active_memory()`, `time.perf_counter()`).
3. **Offline Replay of Genuine Measurements**: Replaying verified empirical execution logs under identical deterministic simulation constraints.
4. **Synthetic Workload Simulation**: Mathematical models (e.g. Poisson arrivals, normal noise, exponential curves) used to evaluate scaling behavior where hardware limits preclude real execution.
5. **Mock Provider Responses**: Programmatic stubs simulating third-party cloud API behavior (e.g. simulated network latency and cost metrics for GPT-4o / Claude Haiku).
6. **Hardcoded / Heuristic Values**: Static table entries or rule priors.

---

## 2. Comprehensive Provenance Audit Matrix

| Metric / Experiment | Initial Value Reported | Measurement Method / Source Code Location | Provenance Classification | Audit Findings & Correction Action |
| :--- | :--- | :--- | :--- | :--- |
| **End-to-End Streaming Smoke Test** | TTFT ~8.7ms, Total 34.9ms (Qwen 0.5B 4-bit) | Live curl to Go Gateway (`:8080`) -> MLX Engine (`:8081`) | **Actual Native MLX Inference** | **VERIFIED REAL**: Executed on Apple M5 Metal GPU. Generated genuine tokens. |
| **Exp 1: Always Strongest Latency & Quality** | Latency 425.4ms, Quality 0.940, Cost $0.280 | `benchmarks/run_experiments.py:120` (`np.random.normal(420, 45)`) | **Mock Provider + Synthetic Noise** | **SIMULATED**: Cloud provider is a mock stub. Latencies were Gaussian sampled around 420ms. Financial cost is simulated. Must be explicitly labeled as a simulation. |
| **Exp 1: Always Cheapest & Adaptive** | Quality 0.812, Cost $0.0385, Latency 215.6ms | `benchmarks/run_experiments.py:90-125` | **Synthetic Workload Simulation** | **SIMULATED**: Routed over static quality priors in a Python dictionary. Must be replaced with empirical run on held-out benchmark. |
| **Exp 2: Quality-Cost Pareto Frontier** | Quality = $0.74 + 0.20(1 - e^{-b/0.006})$ | `benchmarks/run_experiments.py:196` | **Synthetic Formula** | **SIMULATED**: Generated via analytic exponential curve. Must be replaced with actual prompt evaluations across budget thresholds. |
| **Exp 3: Quantization Comparison** | 4-bit: 420MB, 68.4 tps; 8-bit: 680MB, 53.1 tps | `benchmarks/run_experiments.py:230` (Hardcoded list of dicts) | **Hardcoded Values** | **UNVERIFIED PRIOR**: Hardcoded in script. Must run genuine side-by-side benchmark of 4-bit vs 8-bit on Apple Silicon Metal GPU. |
| **Exp 4: Concurrency Scaling** | 14.8 req/s throughput at C=4; 120 tps total | `benchmarks/run_experiments.py:285` (`min(120, 48 * c^0.65)`) | **Synthetic Formula** | **SIMULATED**: Scaled via power law formula. Apple MLX does not support concurrent batch pipelining out of the box without time-slicing; actual completion throughput must be measured. |
| **Exp 5: Memory Admission Degradation** | Rejection thresholds at 2174MB, 932MB | `benchmarks/run_experiments.py:330` | **Deterministic Rule Replay** | **SIMULATED REPLAY**: Emulated memory budget steps. Must be coupled with genuine memory reservation checks. |
| **Exp 6: Fault Tolerance Failover** | 100% failover at t=10..16; latency 135ms | `benchmarks/run_experiments.py:380` | **Synthetic Workload Simulation** | **SIMULATED LOOP**: Validated Go gateway circuit breaker in unit tests (`TestCircuitBreaker`), but experiment script ran standalone mock loop. |
| **Exp 7: Router Generalization** | In-domain 96%, Unseen 88% | `benchmarks/run_experiments.py:425` | **Hardcoded Values** | **HARDCODED**: Must be evaluated on real split with unseen category. |
| **Exp 8: Latency Prediction R² = 0.9696** | R² 0.9696, MAE 15.32ms | `ml/latency_predictor/latency_trainer.py:35` | **Synthetic Workload Simulation** | **SIMULATED TRAINING DATA**: Dataset was synthesized via mathematical formula with 6% Gaussian jitter. The model learned the synthetic formula, artificially inflating R² to 0.9696. Must be retrained on genuine inference logs! |
| **Exp 9: Router Ablation Study** | Quality drop from 0.812 to 0.695 | `benchmarks/run_experiments.py:480` | **Hardcoded Values** | **HARDCODED**: Table values were manually defined. Must run genuine ablation passes. |

---

## 3. Summary of Required Remediations

1. **Remove Fabricated & Formulaic Claims**: Candidly state that initial experimental curves were synthetic prototypes.
2. **Execute Real Hardware Profiling**: Run genuine inference across `Qwen2.5-0.5B-4bit`, `Qwen2.5-0.5B-8bit`, and `Qwen2.5-1.5B-4bit` on the M5 chip to establish true baseline measurements.
3. **Retrain ML Models on Genuine Telemetry**: Collect real inference times and real task correctness metrics on an expanded multi-task corpus.
4. **Separate Local vs Cloud**: Distinctly partition local hardware measurements (zero API cost, memory bounded) from simulated cloud tiers.
