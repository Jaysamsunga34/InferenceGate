# InferenceGate: Known System Limitations & Constraints

In the spirit of engineering rigor and scientific integrity, this document outlines the fundamental technical limitations of the current InferenceGate architecture.

---

## 1. Lack of Continuous Batching & Concurrency Latency Scaling

### Observation
In live concurrent MLX inference (`benchmarks/benchmark_concurrency_scheduling.py`), aggregate throughput remained flat at **6.02–6.12 req/s** (~289–294 aggregate tokens/s) across $C \in \{1, 2, 4\}$, while per-request p50 latency scaled linearly (**165.6 ms $\to$ 326.0 ms $\to$ 655.2 ms**).
### Limitation
The FastAPI/MLX-LM local serving loop executes single-batch generations sequentially/interleaved on the Metal device without continuous batching.
### Mitigation
The Go gateway enforces bounded concurrency and queues excess requests via FIFO or EDF scheduling.

---

## 2. Out-of-Distribution Generalization Without Semantic Embeddings

### Observation
When evaluated on out-of-distribution public prompts (`external_public_60`: GSM8K, AG News, SQuAD), the quality predictor—trained on 270 internal records using surface features (`prompt_length`, `estimated_tokens`, `category`)—under-predicted the need for `Qwen2.5-1.5B-4bit`, causing `adaptive` and `learned_quality` to default to `0.5B-4bit` (25.0% success vs 48.3% for `always_strongest`).
### Mitigation
Future iterations should incorporate dense prompt embeddings (e.g., `all-MiniLM-L6-v2`) and out-of-distribution uncertainty thresholds.

---

## 3. Cold Model Swapping Latency

### Observation
When switching between non-resident models under tight memory budgets (e.g. from `Qwen2.5-0.5B` to `Qwen2.5-1.5B`), the resident model must be evicted from RAM, the Metal buffer cache cleared, and the new model loaded from SSD.
### Limitation
Cold model loading incurs a **600 ms to 1,300 ms** latency penalty. If incoming traffic oscillates rapidly between models with opposite requirements, swapping overhead degrades average TTFT.
### Mitigation
The system retains an LRU cache of up to 2 models resident simultaneously when unified memory headroom permits.

---

## 4. Single-Node Scaling Ceiling

### Observation
The current deployment targets single-machine local environments (macOS ARM64).
### Limitation
InferenceGate does not currently implement distributed tensor parallelism across multiple distinct physical hosts. Scaling beyond 24 GB unified memory requires multi-node clustering or delegating to cloud provider endpoints.
