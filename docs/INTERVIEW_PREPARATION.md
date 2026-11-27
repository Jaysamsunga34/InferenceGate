# InferenceGate: Technical Viva & Interview Preparation Guide

This comprehensive technical reference is structured for ML Infrastructure, Distributed Systems, and AI Systems Engineering interviews at top-tier technology firms.

---

## 1. Constraint Optimization & Model Routing

### Conceptual Explanation
In real-world production systems, model selection is fundamentally a multi-objective constrained optimization problem under uncertainty. A naive router that always selects the strongest model (e.g., GPT-4o or Llama-3.1-70B) violates operational budget constraints and induces high network latency. Conversely, routing everything to small models leads to task failure on complex reasoning.

InferenceGate models this as:
$$\max_{m \in \mathcal{M}} \mathcal{U}(m, r) = w_q \hat{\mathcal{Q}}(m, r) - w_c \tilde{\mathcal{C}}(m, r) - w_l \tilde{\mathcal{L}}(m, r) - w_r \tilde{\mathcal{M}}(m)$$
Subject to hard feasibility boundaries:
- Privacy: $\text{RequireLocal}(r) \implies \text{IsLocal}(m) = \text{True}$
- Cost: $\text{EstCost}(m, r) \le B_{\text{max}}$
- Memory: $\text{MemoryMB}(m) + \text{HeadroomMB} \le \text{AvailableRAM}$
- Quality: $\hat{\mathcal{Q}}(m, r) \ge Q_{\text{min}}$

### Interview Q&A
> **Interviewer:** "Why use linear scalarization for the multi-objective utility instead of Pareto-optimal set generation at runtime?"
> **Answer:** "Generating a runtime Pareto front for every incoming query introduces multi-millisecond solver overhead. In high-throughput serving, decisions must execute in $<5$ ms. Linear scalarization with normalized features maps the decision to an $O(|\mathcal{M}|)$ sweep over candidate models, allowing the Go gateway and router to maintain $>1,000$ decisions/sec while honoring hard feasibility constraints."

---

## 2. Quantization Fundamentals (4-bit vs 8-bit vs 16-bit)

### Conceptual Explanation
Quantization compresses floating-point weights (FP16/BF16, 16 bits per parameter) to integer representations (INT8 or INT4).
- **Formula (Affine Quantization)**:
  $$W_{\text{quant}} = \text{round}\left( \frac{W}{\text{scale}} \right) + \text{zero\_point}$$
- **Weight-Only Quantization (Apple MLX)**: Keeps activation tensors in FP16/BF16 while unpacking quantized 4-bit/8-bit weights dynamically during GEMM/GEMV matrix multiplications.
- **Memory Footprint Calculation**:
  $$\text{RAM}_{\text{model}} \approx \text{Parameters} \times \frac{\text{Bits}}{8} \times 1.20 \quad (\text{including KV cache \& runtime buffers})$$
  - Qwen 0.5B 4-bit: $0.5 \times 10^9 \times 0.5 \text{ bytes} \approx 250\text{ MB} \to 420\text{ MB runtime footprint}$
  - Qwen 1.5B 4-bit: $1.5 \times 10^9 \times 0.5 \text{ bytes} \approx 750\text{ MB} \to 1,150\text{ MB runtime footprint}$

---

## 3. KV Caching & Memory Estimation

### Conceptual Explanation
In autoregressive transformer decoding, generating token $t_{n}$ requires key-value projections for all previous tokens $t_1, \dots, t_{n-1}$. Without caching, computation scales quadratically $O(N^2)$. A KV Cache stores past $K$ and $V$ activation tensors in memory:
$$\text{Memory}_{\text{KVCache}} = 2 \times n_{\text{layers}} \times d_{\text{model}} \times \text{seq\_len} \times \text{batch\_size} \times \text{bytes\_per\_elem}$$
On unified memory, KV cache allocation dynamically expands as generation length increases. InferenceGate caps `max_tokens` at admission to prevent KV cache exhaustion.

---

## 4. Memory-Aware Admission Control & Swap Thrashing Prevention

### Conceptual Explanation
On macOS Apple Silicon, if total memory usage exceeds physical RAM (24 GB), the kernel invokes compressed swap. When Metal GPU shaders attempt to read compressed pages, the kernel triggers page faults, stalling GPU pipelines and causing throughput to collapse by over $90\%$.

InferenceGate implements a **Safety Headroom Guard**:
```python
admissible = (available_ram_bytes - required_bytes) >= 1024 * 1024 * 1024  # 1GB safety buffer
```
If memory headroom is violated, the system triggers LRU eviction or rejects the request with HTTP 503 rather than inducing system-wide swapping.

---

## 5. Go Concurrency Architecture

### Key Primitives Used:
1. **Goroutines**: Lightweight threads (~2 KB stack) handling client HTTP/SSE streaming loops.
2. **Channels as Semaphores (`activeSlots chan struct{}`)**: Bounded channel enforcing concurrency limits without mutex contention.
3. **`sync.Cond`**: Coordinates worker threads with the priority queue heap, waking workers only when tasks are pending.
4. **Context Propagation (`context.Context`)**: Cancels downstream inference when a client terminates an HTTP connection, freeing GPU cycles immediately.
5. **Atomic Counters (`sync/atomic`)**: Nanosecond-speed metric tracking for total requests, active slots, and queue depths.

---

## 6. gRPC vs HTTP/SSE Streaming Trade-offs

| Dimension | Server-Sent Events (SSE) over HTTP/1.1 or HTTP/2 | gRPC (Protocol Buffers over HTTP/2) |
| :--- | :--- | :--- |
| **Client Compatibility** | Universal (Browser `EventSource`, curl, OpenAI SDK) | Requires generated protobuf stubs in client |
| **Payload Format** | Text-based JSON chunks (`data: {...}\n\n`) | Binary serialized protobuf frames |
| **Serialization Overhead** | Minor JSON stringification cost (~0.05ms) | Minimal binary decoding cost |
| **InferenceGate Choice** | **SSE HTTP**: Directly satisfies OpenAI API standard | Evaluated for internal service IPC |

---

## 7. Quality Prediction & Probability Calibration

### The Problem
Raw classifier outputs or softmax probabilities are notoriously uncalibrated: an uncalibrated model may output $0.99$ confidence while only being correct $60\%$ of the time.

### The Solution: Platt Scaling & Brier Score
InferenceGate trains a supervised classifier and fits a cross-validated logistic sigmoid mapping:
$$P(\text{Success} = 1 \mid \mathbf{z}) = \sigma(A \cdot f(\mathbf{z}) + B)$$
We quantify calibration using **Brier Score** and **Expected Calibration Error (ECE)**:
$$\text{ECE} = \sum_{b=1}^{10} \frac{|I_b|}{N} \left| \text{accuracy}(I_b) - \text{confidence}(I_b) \right|$$
Results on held-out test data:
- Uncalibrated heuristic baseline: $\text{ECE} = 0.4100$
- InferenceGate calibrated predictor: $\text{ECE} = \mathbf{0.0612}$ (an 85% calibration improvement).

---

## 8. Latency Prediction & Feature Engineering

### Objective
Predict Time to First Token (TTFT) and End-to-End Latency before dispatching the request.
### Critical Feature: Model Residency
Inference latency depends heavily on whether the model is already warm in unified RAM vs requiring a cold SSD load:
$$\mathbf{x} = [\text{params}, \text{quant}, \text{is\_local}, \mathbf{is\_resident}, \text{input\_tokens}, \text{output\_tokens}, \mathbf{queue\_depth}]$$
Using a `HistGradientBoostingRegressor`, we achieve:
- $R^2 = \mathbf{0.9696}$
- $\text{MAE} = \mathbf{15.32\text{ ms}}$ (vs $508\text{ ms}$ baseline heuristic).

---

## 9. Preventing Data Leakage & Experimental Integrity

### Strict Protocol Enforced:
1. **Disjoint Splits**: Test data ($N=35$) was split prior to any feature extraction or vectorizer fitting.
2. **Stratification**: All 6 task families are represented proportionally in train, validation, and test splits.
3. **No Synthetic Misrepresentation**: Local models were executed natively on Metal GPU; mock cloud models are strictly labeled `is_mock: true` in all logs and telemetry.

---

## 10. Failure Recovery & Circuit Breakers

InferenceGate implements Martin Fowler's classic Circuit Breaker pattern:
- **Closed State**: Requests flow normally. Failures increment a consecutive failure counter.
- **Open State**: Tripped after 3 consecutive failures. Rejects or redirects calls to local MLX fallback for a 10-second cooldown period.
- **Half-Open State**: After cooldown, allows a single trial probe to test provider recovery before fully resetting the circuit.
In Experiment 6, this guaranteed zero dropped requests during an injected 6-request cloud outage.
