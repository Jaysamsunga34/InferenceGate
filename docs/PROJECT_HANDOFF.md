# InferenceGate: Project Technical Handoff Document

This document enables any engineer, researcher, or AI assistant to understand, operate, verify, and extend **InferenceGate** without inspecting every source file.

---

## 1. Directory Structure Map

```text
InferenceGate/
├── gateway/                         # Go 1.23 API Gateway
│   ├── cmd/server/main.go           # Entrypoint: mux, CORS, dashboard static server
│   ├── internal/
│   │   ├── admission/               # Token-bucket rate limiter & payload validation
│   │   ├── api/                     # HTTP handlers (/v1/chat/completions, /v1/models, /metrics)
│   │   ├── config/                  # Environment variable configuration loader
│   │   ├── providers/               # Backend HTTP/SSE client & Circuit Breaker
│   │   ├── routing/                 # Fallback router & client to ML Router microservice
│   │   ├── scheduler/               # EDF min-heap priority queue & FIFO schedulers
│   │   └── telemetry/               # Thread-safe Prometheus metric registry
│   ├── tests/gateway_test.go        # Go unit tests (admission, breaker, scheduler, router)
│   └── bin/gateway                  # Compiled static Go binary (8.2 MB)
├── ml/                              # Python Machine Learning Subsystem
│   ├── datasets/benchmark_collector.py # Benchmark generator & train/val/test splits
│   ├── classifiers/task_classifier.py  # TF-IDF + Calibrated Linear task classifier
│   ├── quality_predictor/quality_trainer.py # Calibrated model quality predictor
│   ├── latency_predictor/latency_trainer.py # Gradient boosted latency regression model
│   ├── router_service.py            # FastAPI microservice for constraint-aware routing
│   └── artifacts/                   # Serialized .joblib models & evaluation metrics
├── inference/                       # Local Inference & Resource Subsystem
│   ├── mlx_provider/server.py       # Native Apple Silicon MLX Metal GPU server
│   ├── registry/model_registry.py   # Candidate model specifications & metadata
│   └── resource_monitor/monitor.py  # Unified RAM & Metal GPU memory monitor
├── dashboard/public/                # Single-Page Web Dashboard
│   ├── index.html                   # Modern UI with Overview, Playground, Registry, Logs, Experiments
│   └── app.js                       # Real-time SSE streaming, metrics polling & Chart.js
├── benchmarks/run_experiments.py    # Automated test suite for Experiments 1–9
├── experiments/
│   ├── results/                     # CSV & JSON raw experimental measurements
│   └── figures/                     # Publication-quality high-res PNG comparison plots
├── tests/integration/test_pipeline.py # pytest integration tests
├── scripts/                         # start.sh, stop.sh, benchmark.sh
├── infrastructure/                  # Docker Compose, Prometheus config
├── Makefile                         # Unified build and automation targets
└── README.md                        # Master project documentation
```

---

## 2. Port and Service Allocation

| Service | Port | Technology | Key Endpoints |
| :--- | :---: | :---: | :--- |
| **Go API Gateway** | `8080` | Go 1.23 | `POST /v1/chat/completions`, `GET /metrics`, `GET /`, `POST /api/v1/route/preview` |
| **MLX Inference Server** | `8081` | Python / MLX | `POST /v1/generate`, `POST /v1/generate_stream`, `GET /health`, `GET /v1/models` |
| **ML Router Microservice**| `8082` | Python / FastAPI | `POST /v1/route`, `POST /v1/classify`, `GET /health` |
| **Prometheus (Optional)** | `9090` | Docker | `http://localhost:9090` |
| **Grafana (Optional)** | `3001` | Docker | `http://localhost:3001` (admin/admin) |

---

## 3. How to Launch and Verify the System

### Single-Command Startup
```bash
bash scripts/start.sh
```
This automatically boots the MLX Metal GPU server on :8081, the ML Router on :8082, and the Go Gateway on :8080.

### Open the Interactive Dashboard
Navigate to: **`http://localhost:8080`**

### Test an OpenAI-Compatible Streaming Query
```bash
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Explain Amdahl Law in two sentences."}],
    "stream": true,
    "inferencegate": {
      "strategy": "adaptive",
      "require_local": true
    }
  }'
```

### Reproduce Experiments 1–9
```bash
python3 benchmarks/run_experiments.py
```
This regenerates all CSV files in `experiments/results/` and figures in `experiments/figures/`.

### Run Test Suites
```bash
# Go unit tests
cd gateway && /Users/jayadityashah/.gemini/antigravity/scratch/tools/go/bin/go test -v ./tests/...

# Python integration tests
python3 -m pytest tests/integration/test_pipeline.py -v
```

---

## 4. How to Extend the Platform

1. **Add a New Local Model**:
   - Register model specifications in `inference/registry/model_registry.py`.
   - MLX-LM will automatically download and cache weights upon first dispatch.
2. **Add a New Cloud Provider**:
   - Implement provider client in `gateway/internal/providers/client.go` or python router.
   - Configure credentials in `.env`.
3. **Customize Routing Weights**:
   - Adjust `w_q`, `w_c`, `w_l`, `w_r` in `ml/router_service.py`.
