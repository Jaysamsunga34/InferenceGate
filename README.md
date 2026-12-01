# InferenceGate: Adaptive LLM Routing & Resource-Constrained Inference Platform

[![Go Version](https://img.shields.io/badge/Go-1.23.4-00ADD8?logo=go)](https://golang.org)
[![Python Version](https://img.shields.io/badge/Python-3.14-3776AB?logo=python)](https://python.org)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%20GPU-000000?logo=apple)](https://developer.apple.com/metal/)
[![API Compatibility](https://img.shields.io/badge/API-OpenAI%20Compatible-412991?logo=openai)](https://platform.openai.com)
[![Tests](https://img.shields.io/badge/Tests-14%2F14%20Passing-brightgreen)](tests/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**InferenceGate** is an adaptive, constraint-aware LLM routing and serving platform engineered for **Apple Silicon (macOS ARM64, Metal GPU)** and hybrid inference environments. It pairs a high-concurrency **Go API Gateway** with **native Apple MLX Metal GPU local inference** and a **constraint-aware machine learning router** that balances predicted task quality, latency deadlines, financial budgets, unified memory headroom, and data privacy.

---

## Architecture Overview

```mermaid
flowchart TD
    Client["Client / SDK / Dashboard"] -->|OpenAI SSE / JSON| GW["Go API Gateway (:8080)"]

    subgraph Gateway ["Go API Gateway Engine"]
        Adm["Token Bucket & Atomic Memory/Budget Guard"]
        Sched["EDF Priority Queue & FIFO Scheduler"]
        CB["Circuit Breaker & Fallback Guard"]
        Prom["Prometheus Metrics & W3C Trace Context"]
    end

    GW --> Adm
    Adm --> Sched
    Sched --> CB

    subgraph MLRouter ["ML Routing Service (:8082)"]
        TC["Task Classifier (TF-IDF + NB)"]
        QP["Quality Predictor (Calibrated RF, ECE=0.0404)"]
        LP["Latency Predictor (HistGBR, R²=0.9796)"]
        Opt["Constrained Utility Optimization Engine"]
    end

    GW -.->|POST /v1/route| MLRouter
    TC --> Opt
    QP --> Opt
    LP --> Opt

    subgraph LocalEngine ["Apple MLX Local Engine (:8081)"]
        MemMon["Atomic Unified RAM & Metal Monitor"]
        LRU["LRU Model Cache & Evictor"]
        M1["Qwen2.5-0.5B-Instruct-4bit (325MB Metal)"]
        M2["Qwen2.5-0.5B-Instruct-8bit (548MB Metal)"]
        M3["Qwen2.5-1.5B-Instruct-4bit (936MB Metal)"]
    end

    subgraph CloudEngine ["Optional Mock Cloud Tier (Simulation Only)"]
        CloudFast["mock-cloud-tier2-fast"]
        CloudFrontier["mock-cloud-tier1-frontier"]
    end

    CB -->|Metal GPU Stream| LocalEngine
    CB -.->|Simulated API| CloudEngine
    MemMon --> LRU
```

---

## Original Algorithmic Contributions

1. **Constrained Multi-Objective Utility Routing**:
   Selects $m^* \in \mathcal{M}_{\text{feasible}}$ maximizing $\mathcal{U}(m, r) = w_q \hat{\mathcal{Q}}(m, r) - w_c \tilde{\mathcal{C}}(m, r) - w_l \tilde{\mathcal{L}}(m, r) - w_r \tilde{\mathcal{M}}(m)$ subject to hard privacy (`require_local`), budget, atomic memory headroom (1,024 MB reserve), minimum quality, and circuit-breaker feasibility filters.
2. **Platt-Scaled Quality Prediction**:
   Trained a calibrated Random Forest quality predictor on genuine local MLX evaluations, achieving **0.9118 accuracy**, **0.0748 Brier score**, and **0.0404 ECE** (vs. 0.5147 accuracy / 0.3051 Brier / 0.2353 ECE baseline heuristic).
3. **Hardware-Grounded Latency Regression**:
   Trained a `HistGradientBoostingRegressor` on genuine Metal GPU telemetry, achieving **31.83 ms MAE** and **$R^2 = 0.9796$** (vs. 218.22 ms MAE / $R^2 = 0.2027$ baseline heuristic).
4. **Atomic Memory & Budget Reservations**:
   Thread-safe reentrant reservations in both Go (`sync.Mutex`) and Python (`threading.RLock`) prevent concurrent requests from independently passing admission checks and collectively exhausting unified memory.

---

## Actual Technology Stack

- **API Gateway & Scheduler**: Go 1.23 (`net/http`, goroutines, channels, `container/heap`, `sync/atomic`), OpenAI-compatible SSE streaming, W3C `traceparent` propagation.
- **Local Inference**: Apple MLX (`mlx 0.32.5`, `mlx-lm 0.32.2`), Metal GPU acceleration, `psutil`.
- **ML & Experimentation**: Python 3.14, Scikit-learn, NumPy, Pandas, SQLite (`ml/tracking/experiment_tracker.py`).
- **Observability & Dashboard**: Single-page HTML/Tailwind/Chart.js dashboard served at `:8080`, Prometheus `/metrics`, Docker Compose (`prometheus`, `grafana`, `redis`).

---

## Verified Benchmark Results (Apple M5, 24 GB Unified Memory)

### 1. Local MLX Model Profiling (`benchmarks/verify_local_inference.py`)
| Model | Quantization | Cold Load | Median TTFT | Mean Speed | Peak Metal Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct-4bit` | 4-bit | 0.738 s | 11.6 ms | 289.8 tok/s | 325.4 MB |
| `Qwen2.5-0.5B-Instruct-8bit` | 8-bit | 0.589 s | 15.7 ms | 184.2 tok/s | 548.1 MB |
| `Qwen2.5-1.5B-Instruct-4bit` | 4-bit | 0.684 s | 32.8 ms | 113.9 tok/s | 935.8 MB |

### 2. Adaptive Routing Baseline Comparison (Offline Replay of Genuine Local MLX Data)
Evaluated across 90 internal held-out prompts and 60 out-of-distribution public prompts (20 GSM8K, 20 AG News, 20 SQuAD) under a 650 ms latency SLA and 1,000 MB memory budget:

| Strategy (Internal Held-Out, N=90) | Objective Score | Success Rate | Mean Latency | Peak Metal | SLA Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `always_strongest` (`1.5b-4bit`) | 0.2941 | 23.3% | 808.1 ms | 935.8 MB | 69 / 90 (76.7%) |
| `always_cheapest` (`0.5b-4bit`) | 0.3441 | 36.7% | 330.8 ms | 325.4 MB | 1 / 90 (1.1%) |
| `round_robin` | 0.3109 | 26.7% | 556.7 ms | 603.1 MB | 31 / 90 (34.4%) |
| `rule_based` | 0.2885 | 31.1% | 590.5 ms | 549.2 MB | 33 / 90 (36.7%) |
| `learned_quality` | **0.3716** | **37.8%** | 620.1 ms | 736.1 MB | 48 / 90 (53.3%) |
| `adaptive` (InferenceGate) | 0.3552 | **37.8%** | **332.4 ms** | **332.8 MB** | **1 / 90 (1.1%)** |
| `offline_oracle` (Upper Bound) | 0.4009 | 41.1% | 457.3 ms | 536.4 MB | 19 / 90 (21.1%) |

- **In-Domain Gain**: `adaptive` matches peak task success (**37.8%**) while reducing mean latency by **46.4%** (332.4 ms vs 620.1 ms), peak Metal memory by **54.8%** (332.8 MB vs 736.1 MB), and SLA violations by **97.9%** (1 vs 48) compared to unconstrained `learned_quality`.
- **Out-of-Distribution Generalization (External 60 prompts)**: Without semantic prompt embeddings, `adaptive` and `learned_quality` under-routed harder OOD GSM8K/SQuAD prompts to `0.5b-4bit` (0.1548 score, 25.0% success), whereas `always_strongest` (`1.5b-4bit`) scored 0.3499 (48.3% success) and `offline_oracle` reached 0.4564 (60.0% success). See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for full details.

### 3. Live Concurrent MLX Inference (`benchmarks/benchmark_concurrency_scheduling.py`)
| Concurrency | Completed | Wall Clock | Throughput | Aggregate Speed | p50 Latency | p95 Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C=1` | 8 | 1.33 s | 6.02 req/s | 289.0 tok/s | 165.6 ms | 170.3 ms |
| `C=2` | 8 | 1.31 s | 6.12 req/s | 293.6 tok/s | 326.0 ms | 329.0 ms |
| `C=4` | 8 | 1.31 s | 6.10 req/s | 292.8 tok/s | 655.2 ms | 763.1 ms |

---

## Installation & Quickstart

### Prerequisites
- Apple Silicon Mac (macOS ARM64), Python 3.11+, Go 1.22+.
- Install Python dependencies:
  ```bash
  pip3 install -r requirements.txt
  ```

### Launch Platform
```bash
bash scripts/start.sh
# Web Dashboard: http://localhost:8080
# OpenAI Endpoint: http://localhost:8080/v1/chat/completions
```

### Run Streaming Inference
```bash
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Explain Amdahl Law in two sentences."}],
    "stream": true,
    "inferencegate": {"strategy": "adaptive", "require_local": true}
  }'
```

### Reproduce Benchmarks & Tests
```bash
# 1. Go unit tests with race detector (8/8 pass)
cd gateway && go test -race -v ./tests/... && cd ..

# 2. Python integration tests (6/6 pass)
python3 -m pytest tests/integration/test_pipeline.py -v

# 3. Reproduce routing comparison & Pareto frontiers
python3 benchmarks/run_real_routing_eval.py

# 4. Reproduce live concurrency & cancellation benchmark
python3 benchmarks/benchmark_concurrency_scheduling.py
```

---

## Security, Privacy & Limitations
- **Localhost-Only Defaults & Auth**: All services bind to `127.0.0.1` by default; setting `GATEWAY_API_KEY` enables constant-time Bearer authentication. See [SECURITY.md](SECURITY.md) for deployment guidance, generated-code execution limits, and `.joblib` artifact trust requirements.
- **Prompt Privacy**: Raw prompts and responses are not logged by default (only a truncated SHA-256 hash is stored for request correlation). Setting `require_local: true` strictly excludes external cloud providers across all strategies and fallbacks.
- **No Continuous Batching**: Single-device MLX serializes GPU execution, keeping aggregate throughput flat (~6.1 req/s) as concurrency rises.
- **OOD Generalization**: Surface-level features without semantic embeddings under-route unfamiliar OOD GSM8K/SQuAD prompts.
- **Mock Cloud Simulation**: Hybrid cloud cost experiments use deterministic mock stubs (`is_mock: true`), not live paid cloud APIs.
- **Attribution**: Informed by [RouteLLM](https://arxiv.org/abs/2406.18665), [FrugalGPT](https://arxiv.org/abs/2305.05176), [LiteLLM](https://github.com/BerriAI/litellm), and [Apple MLX](https://github.com/ml-explore/mlx). See [docs/THIRD_PARTY_ATTRIBUTION.md](docs/THIRD_PARTY_ATTRIBUTION.md).

## Documentation Index
- [Final Verification Report](docs/FINAL_VERIFICATION_REPORT.md)
- [Experiment Provenance Ledger](docs/EXPERIMENT_PROVENANCE.md)
- [Experimental Results & Tables](docs/EXPERIMENTS.md)
- [Feature Completion Matrix](docs/FEATURE_COMPLETION_MATRIX.md)
- [Architecture Specification](docs/ARCHITECTURE.md)
- [Algorithms & Math](docs/ALGORITHMS.md)
- [Technical Decisions (ADR)](docs/TECHNICAL_DECISIONS.md)
- [Limitations](docs/LIMITATIONS.md)
- [Project Handoff](docs/PROJECT_HANDOFF.md)
- [Resume Bullets](docs/RESUME_BULLETS.md)
