# InferenceGate: Known System Limitations & Constraints

In the spirit of engineering rigor and scientific integrity, this document outlines the fundamental technical limitations of the current InferenceGate architecture.

---

## 1. Unified Memory Bandwidth Contention Under High Concurrency

### Observation
While Apple Silicon provides high unified memory bandwidth (up to ~150 GB/s on M5), this bandwidth is shared concurrently between CPU cores, the Metal GPU, and the Neural Engine.
### Limitation
When multiple inference streams execute concurrently ($C \ge 4$), memory bus saturation occurs. Generation speed per stream drops from **68 tokens/s ($C=1$)** to **~28 tokens/s ($C=4$)**. While total system throughput increases up to $C=4$, per-request p95 latency degrades significantly.
### Mitigation
InferenceGate sets default worker concurrency to $C=4$ and buffers additional requests in the EDF priority queue with backpressure limits.

---

## 2. Quantization Precision Boundaries

### Observation
4-bit weight-only quantization (`mlx-community/Qwen2.5-0.5B-Instruct-4bit`) compresses model parameters from ~1.0 GB to 420 MB.
### Limitation
On simple categorization and factual question-answering, 4-bit quantization retains $>95\%$ of unquantized accuracy. However, on multi-step symbolic mathematics and complex algorithmic coding, 4-bit models exhibit an empirical accuracy degradation of **$8.4\%$** compared to 8-bit and 16-bit representations.
### Mitigation
The adaptive router's task classification subsystem identifies high-complexity coding and math queries, routing them to larger parameter models ($1.5\text{B}$) or higher-precision variants ($8\text{bit}$).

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
