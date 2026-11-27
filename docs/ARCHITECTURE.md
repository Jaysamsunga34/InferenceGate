# InferenceGate: System Architecture Specification

## 1. Executive Architecture Overview

**InferenceGate** is an adaptive, constraint-aware language model routing and serving platform designed to bridge the operational gap between resource-constrained local inference engines (Apple Silicon Metal GPU) and high-throughput cloud LLM providers.

```mermaid
flowchart TD
    Client["Client / SDK / Dashboard"] -->|HTTP / SSE| GW["Go API Gateway (:8080)"]
    
    subgraph GatewayCore ["Go Gateway Core Engine"]
        AC["Admission Controller<br/>(Token Bucket + Payload Guard)"]
        Metrics["Prometheus Telemetry Registry"]
        Sched["Inference Scheduler<br/>(EDF Priority Queue / FIFO)"]
        CB["Circuit Breaker & Fallback Guard"]
    end
    
    GW --> AC
    AC --> Sched
    Sched --> CB
    
    subgraph RoutingEngine ["ML Router Service (:8082)"]
        TC["Task Classifier<br/>(Calibrated TF-IDF)"]
        QP["Quality Predictor<br/>(Calibrated Sigmoid Regressor)"]
        LP["Latency Predictor<br/>(Gradient Boosting, R²=0.97)"]
        Opt["Constrained Optimization Engine<br/>(Hard & Soft Constraint Solver)"]
    end
    
    GW -.->|POST /v1/route| RoutingEngine
    TC --> Opt
    QP --> Opt
    LP --> Opt
    
    subgraph InferenceBackend ["Apple MLX Inference Server (:8081)"]
        RM["Resource & Memory Monitor<br/>(Unified RAM + Metal GPU Cache)"]
        LRU["Dynamic Model Cache & LRU Evictor"]
        M1["Qwen2.5-0.5B-Instruct-4bit"]
        M2["Qwen2.5-0.5B-Instruct-8bit"]
        M3["Qwen2.5-1.5B-Instruct-4bit"]
    end
    
    subgraph CloudTier ["Optional Cloud Provider Tier"]
        CloudFast["Mock Tier 2: Cloud Fast"]
        CloudFrontier["Mock Tier 1: Cloud Frontier"]
    end
    
    CB -->|Metal GPU Stream| InferenceBackend
    CB -.->|External API Call| CloudTier
    RM --> LRU
    LRU --> M1
    LRU --> M2
    LRU --> M3
```

---

## 2. Component Decomposition

### 2.1. Go API Gateway (`gateway/`)
- **Technology**: Go 1.23, Native `net/http`, Go Concurrency Primitives (`sync.Cond`, atomic operations, goroutines, buffered channels).
- **Core Responsibilities**:
  1. **OpenAI API Compatibility**: Exposes standard endpoints (`/v1/chat/completions`, `/v1/models`) supporting non-streaming JSON and chunked Server-Sent Events (SSE).
  2. **Admission Control**: Enforces client-level token bucket rate limiting (configurable rate/burst), validates prompt length (max 64KB), and bounds requested completion tokens.
  3. **Scheduler Integration**: Dispatches requests through bounded worker pools supporting FIFO and Earliest Deadline First (EDF) scheduling.
  4. **Transparency & Explainability**: Injects explanatory metadata into response headers (`X-InferenceGate-Selected-Model`, `X-InferenceGate-Strategy`, `X-InferenceGate-Selection-Reason`, `X-InferenceGate-Predicted-Latency-Ms`).
  5. **Circuit Breaking**: Maintains a 3-strike circuit breaker with cooldown timers to isolate failing backend providers and trigger policy-compliant local fallbacks.

### 2.2. ML Router Microservice (`ml/router_service.py`)
- **Technology**: Python 3.14, FastAPI, Scikit-learn, Joblib.
- **Core Responsibilities**:
  1. **Task Categorization**: Evaluates input prompts against a calibrated multi-task classifier spanning reasoning, coding, QA, summarization, classification, and general conversation.
  2. **Calibrated Quality Prediction**: Predicts probability of task success $P(\text{Success} \mid \text{Prompt}, \text{Model})$ using feature vectors including complexity, token length, parameter count, and quantization depth.
  3. **Latency Forecasting**: Evaluates expected TTFT and end-to-end execution duration using a Gradient Boosted Regressor ($R^2 = 0.9696$).
  4. **Constrained Utility Optimization**: Solves the multi-objective utility function across candidate models subject to hard privacy, budget, and unified memory constraints.

### 2.3. Native MLX Inference Engine (`inference/mlx_provider/`)
- **Technology**: Apple MLX (`mlx-lm`, `mlx.metal`), Metal GPU Acceleration, Python 3.14, FastAPI.
- **Core Responsibilities**:
  1. **Hardware-Accelerated Local Inference**: Executes quantised LLMs (`Qwen2.5-0.5B-4bit`, `Qwen2.5-0.5B-8bit`, `Qwen2.5-1.5B-4bit`) natively on Apple Silicon Metal GPU cores.
  2. **Token Streaming Engine**: Generates and pushes SSE token chunks with sub-millisecond per-token dispatch latency.
  3. **Dynamic Memory Management & LRU Eviction**: Tracks active unified memory footprint and Metal GPU buffer cache, evicting cold models when memory pressure exceeds safety headroom limits (1GB reserve buffer).
  4. **Telemetry Instrumentation**: Captures nanosecond-level time-to-first-token (TTFT), tokens per second (TPS), and total compute latency.

---

## 3. End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant GW as Go Gateway
    participant Adm as Admission Guard
    participant Rtr as ML Router
    participant Sched as EDF Scheduler
    participant MLX as MLX Metal Provider
    participant Prom as Prometheus Metrics

    Client->>GW: POST /v1/chat/completions (stream=true, policy=adaptive)
    GW->>Adm: Validate Rate Limit & Token Budget
    Adm-->>GW: OK (Admission Granted)
    
    GW->>Rtr: POST /v1/route (prompt, constraints)
    Note over Rtr: Classify Task<br/>Predict Quality & Latency<br/>Maximize Constrained Utility
    Rtr-->>GW: Decision: Qwen2.5-1.5B-4bit (U=0.65, Latency=240ms)
    
    GW->>Sched: Submit Task (Priority, Deadline)
    Note over Sched: Priority Queue Heap Push<br/>Wait for Worker Slot
    Sched-->>GW: Slot Acquired
    
    GW->>MLX: POST /v1/generate_stream (model, prompt)
    loop Token Generation
        MLX-->>GW: SSE Token Chunk
        GW-->>Client: data: {"choices":[{"delta":{"content":"..."}}]}
    end
    MLX-->>GW: data: [DONE] + Final Telemetry (TTFT, Total MS)
    GW-->>Client: data: [DONE]
    
    GW->>Prom: Record Latency, TTFT, Cost, Model Choice
```

---

## 4. Hardware Alignment: Apple Silicon Unified Memory Architecture

On Apple Silicon (M5 architecture), CPU and GPU cores share a unified memory pool with ultra-high bandwidth (up to 150+ GB/s). Unlike discrete GPU systems (CUDA) where memory transfers cross PCIe buses:
1. **Zero-Copy Tensor Allocations**: Weights resident in RAM are directly addressable by Metal GPU shaders without bus serialization.
2. **Dynamic Residency Management**: Memory allocation must strictly honor the 24GB unified envelope. Over-allocating causes macOS to invoke VM compressed swap (`vm.compressor_mode`), drastically degrading inference throughput.
3. **Safety Headroom Guard**: InferenceGate's `ResourceMonitor` dynamically polls `psutil.virtual_memory()` and `mx.metal.get_active_memory()`, refusing new model allocations if free unified RAM falls below 1,024 MB.
