# InferenceGate: Final Technical Audit & Verification Report

**Target Architecture:** Apple Mac with Apple M5 processor, 10 CPU cores, Metal GPU acceleration, 24 GB Unified Memory, macOS Darwin 25.6.0.

---

## 1. Executive Summary

1. **Provenance Audit**: All synthetic simulations in `benchmarks/run_experiments.py` (Gaussian latencies, exponential Pareto curves, power-law concurrency) have been explicitly separated and documented in `docs/EXPERIMENT_PROVENANCE.md`.
2. **Genuine Local Inference**: Benchmarked all three local models (`Qwen2.5-0.5B-4bit`, `Qwen2.5-0.5B-8bit`, `Qwen2.5-1.5B-4bit`) natively on Apple M5 Metal GPU across 150 held-out prompts (90 internal + 60 external public prompts = 450 genuine evaluations).
3. **Real Adaptive Routing Evaluation**: Evaluated all 7 routing policies (`always_strongest`, `always_cheapest`, `round_robin`, `rule_based`, `learned_quality`, `adaptive`, `offline_oracle`) via offline replay of genuine local MLX telemetry (`benchmarks/run_real_routing_eval.py`).
4. **Live Concurrency & Cancellation**: Replaced sleep-based concurrency simulation with genuine concurrent HTTP/SSE requests through the Go Gateway (`:8080`) to the MLX server (`:8081`), and fixed EDF scheduler context propagation so client disconnects halt worker token generation.
5. **Test & Race Safety**: Passed **8/8 Go unit tests under `go test -race`** and **6/6 Python integration tests (`pytest`)**.

---

## 2. Verified Local Hardware Measurements

| Model Configuration | Quantization | Cold Load | Median TTFT | Mean Speed | Peak Metal Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct-4bit` | 4-bit | 0.738 s | 11.6 ms | 289.8 tok/s | 325.4 MB |
| `Qwen2.5-0.5B-Instruct-8bit` | 8-bit | 0.589 s | 15.7 ms | 184.2 tok/s | 548.1 MB |
| `Qwen2.5-1.5B-Instruct-4bit` | 4-bit | 0.684 s | 32.8 ms | 113.9 tok/s | 935.8 MB |

**Coding Evaluation (Syntax Validity vs Functional Unit-Test Pass Rate)**:
- `qwen-0.5b-4bit`: 6.7% syntax valid, 0.0% isolated unit-test pass.
- `qwen-0.5b-8bit`: 33.3% syntax valid, 6.7% isolated unit-test pass.
- `qwen-1.5b-4bit`: 33.3% syntax valid, 13.3% isolated unit-test pass.

---

## 3. Adaptive Routing & ML Predictor Validation

- **Quality Predictor (`Calibrated_Random_Forest`, 270 internal records)**: Accuracy = **0.9118**, Brier = **0.0748**, ECE = **0.0404** (vs Baseline Heuristic: 0.5147 acc, 0.3051 Brier, 0.2353 ECE).
- **Latency Predictor (`HistGradientBoostingRegressor`, 270 internal records)**: MAE = **31.83 ms**, RMSE = **46.81 ms**, **$R^2 = 0.9796$** (vs Baseline Heuristic: 218.22 ms MAE, $R^2 = 0.2027$).
- **In-Domain Routing (`internal_heldout_90`, SLA=650ms, Mem=1000MB)**: `adaptive` matched peak success (**37.8%**) while cutting mean latency **46.4%** (332.4 ms vs 620.1 ms), peak Metal memory **54.8%** (332.8 MB vs 736.1 MB), and SLA violations **97.9%** (1/90 vs 48/90) vs `learned_quality`.
- **Out-of-Distribution Routing (`external_public_60`: GSM8K, AG News, SQuAD)**: Without prompt embeddings, `adaptive` and `learned_quality` under-routed OOD prompts to `0.5b-4bit` (0.1548 score, 25.0% success), whereas `always_strongest` (`1.5b-4bit`) achieved 0.3499 (48.3% success) and `offline_oracle` achieved 0.4564 (60.0% success).

---

## 4. Live Concurrency & Scheduling Measurements

| Concurrency | Completed | Wall Clock | Throughput | Aggregate Speed | p50 Latency | p95 Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C=1` | 8 | 1.33 s | 6.02 req/s | 289.0 tok/s | 165.6 ms | 170.3 ms |
| `C=2` | 8 | 1.31 s | 6.12 req/s | 293.6 tok/s | 326.0 ms | 329.0 ms |
| `C=4` | 8 | 1.31 s | 6.10 req/s | 292.8 tok/s | 655.2 ms | 763.1 ms |

- **FIFO vs EDF Overload Replay (24 requests at 25 req/s, 2 slots)**: FIFO had 21/24 (87.5%) deadline misses; non-dropping EDF had 23/24 (95.8%) misses due to the classic EDF domino effect under sustained overload.

---

## 5. Verification Test Results

- **Go Gateway (`go test -race -v ./tests/...`)**: **8/8 PASSED** with zero data races.
- **Python Integration (`pytest tests/integration/test_pipeline.py -v`)**: **6/6 PASSED** (zero data leakage, predictor schemas, atomic memory reservation bounds, privacy enforcement across all 6 strategies, infeasibility fallback, ECE math).
- **Live E2E Smoke Test**: Verified `scripts/start.sh`, `/health`, `/api/v1/route/preview`, SSE streaming `/v1/chat/completions`, `/metrics`, `/api/v1/requests`, and `scripts/stop.sh`.
