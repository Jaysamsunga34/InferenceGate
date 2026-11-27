# InferenceGate: Mathematical Formulations & Algorithm Design

## 1. Constraint-Aware Model Routing Formulation

The core contribution of InferenceGate is an original, multi-objective constrained optimization formulation that balances task quality, financial cost, execution latency, and unified memory resource footprint.

### 1.1. Optimization Objective

Given an incoming request $r$ characterized by prompt text $x$, token limit $T_{\text{max}}$, and policy constraints $\mathcal{C}$, the router selects the optimal model $m^* \in \mathcal{M}_{\text{feasible}}$ that maximizes the objective utility function:

$$\max_{m \in \mathcal{M}_{\text{feasible}}} \mathcal{U}(m, r)$$

Where the utility function $\mathcal{U}(m, r)$ is defined as:

$$\mathcal{U}(m, r) = w_q \cdot \hat{\mathcal{Q}}(m, r) - w_c \cdot \tilde{\mathcal{C}}(m, r) - w_l \cdot \tilde{\mathcal{L}}(m, r) - w_r \cdot \tilde{\mathcal{M}}(m)$$

With standard default weights:
- $w_q = 1.00$ (Quality weight)
- $w_c = 0.40$ (Financial cost weight)
- $w_l = 0.25$ (Latency weight)
- $w_r = 0.15$ (Resource / unified memory footprint weight)

### 1.2. Normalization Functions

To ensure scale invariance across heterogeneous metrics:
- **Cost Normalization**:
  $$\tilde{\mathcal{C}}(m, r) = \frac{\text{EstCost}(m, r)}{C_{\text{ref}}} \quad \text{where } C_{\text{ref}} = \$0.010$$
  Local inference has $\text{EstCost}(m, r) = \$0.000$, granting a competitive utility advantage over external paid cloud APIs.
- **Latency Normalization**:
  $$\tilde{\mathcal{L}}(m, r) = \frac{\hat{\mathcal{L}}(m, r)}{L_{\text{ref}}} \quad \text{where } L_{\text{ref}} = 500\text{ ms}$$
- **Memory Normalization**:
  $$\tilde{\mathcal{M}}(m) = \begin{cases} \frac{\text{MemoryMB}(m)}{M_{\text{ref}}} & \text{if } m \text{ is local} \\ 0 & \text{if } m \text{ is cloud} \end{cases} \quad \text{where } M_{\text{ref}} = 2,000\text{ MB}$$

---

## 2. Constraint Taxonomy

### 2.1. Hard Constraints (Mandatory Feasibility Filters)
A candidate model $m$ is admitted to $\mathcal{M}_{\text{feasible}}$ if and only if all hard constraints evaluate to true:

1. **Privacy Restriction**:
   $$\text{RequireLocal}(r) \implies \text{IsLocal}(m) = \text{True}$$
   If local privacy is requested, external cloud endpoints are strictly excluded.

2. **Budget Constraint**:
   $$\text{EstCost}(m, r) \le B_{\text{max}}(r) \quad \text{if } B_{\text{max}}(r) > 0$$

3. **Memory Admission Threshold**:
   For local models not currently loaded in unified memory:
   $$\text{MemoryMB}(m) + \text{HeadroomMB} \le \text{AvailableRAM}_{\text{system}}$$
   Where $\text{HeadroomMB} = 1,024\text{ MB}$ is reserved for the operating system and Metal GPU texture buffers.

4. **Minimum Quality Threshold**:
   $$\hat{\mathcal{Q}}(m, r) \ge Q_{\text{min}}(r) \quad \text{if } Q_{\text{min}}(r) > 0$$

5. **Provider Circuit Breaker State**:
   $$\text{CircuitState}(m) \neq \text{Open}$$

If $\mathcal{M}_{\text{feasible}} = \emptyset$, the system rejects the request with HTTP 503 Service Unavailable or defaults to the minimum local fallback model depending on configured strictness.

---

## 3. Supervised Machine Learning Subsystems

### 3.1. Task Classification
Input prompt $x$ is mapped to task category $y \in \mathcal{Y}$:
$$\mathcal{Y} = \{\text{math\_reasoning}, \text{coding}, \text{question\_answering}, \text{summarization}, \text{classification}, \text{general}\}$$

- **Feature Space**: Sublinear TF-IDF vectorization with word and bigram tokens ($N \le 2,500$ features).
- **Model**: Multinomial Naive Bayes / Calibrated Logistic Regression.
- **Decision Rule**:
  $$\hat{y} = \arg\max_{c \in \mathcal{Y}} P(y = c \mid x)$$

### 3.2. Calibrated Model Quality Prediction
The router estimates task success probability $\hat{\mathcal{Q}}(m, r) \in [0, 1]$.
- **Features**: Prompt character length, estimated token count, task complexity score, model parameter count ($B$), quantization bit depth, model locality flag, and one-hot encoded task category.
- **Calibration via Platt Scaling / Sigmoid**:
  $$P(\text{Success} = 1 \mid \mathbf{z}) = \frac{1}{1 + \exp(A \cdot f(\mathbf{z}) + B)}$$
  Where $f(\mathbf{z})$ is the raw classifier output, and parameters $A, B$ are fitted on validation splits via cross-validation to minimize log-loss.
- **Evaluation**: Assessed via Brier Score and Expected Calibration Error (ECE):
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
  $$\text{ECE} = \sum_{b=1}^B \frac{|I_b|}{N} \left| \text{acc}(I_b) - \text{conf}(I_b) \right|$$
  Our calibrated model achieved $\text{ECE} = 0.0612$, compared to $0.4100$ for baseline heuristics.

### 3.3. Gradient Boosted Latency Regression
Predicts total end-to-end execution latency $\hat{\mathcal{L}}(m, r)$ and Time to First Token (TTFT).
- **Features**:
  $$\mathbf{x}_{\text{lat}} = \left[ \text{params}_B, \text{quant\_bits}, \text{is\_local}, \text{is\_resident}, \text{input\_tokens}, \text{output\_tokens}, \text{queue\_depth} \right]$$
- **Model**: HistGradientBoostingRegressor (150 trees, max depth 6).
- **Performance**:
  - Test MAE: **153.21 ms** (vs 508.08 ms heuristic baseline)
  - Test $R^2$: **0.9696**

---

## 4. Scheduling & Admission Control Algorithms

### 4.1. Earliest Deadline First (EDF) Scheduling
The scheduler maintains a min-heap priority queue ordered by deadline:
$$\text{Task}_i \prec \text{Task}_j \iff \text{Deadline}_i < \text{Deadline}_j$$
Tie-breaking evaluates priority followed by task creation timestamp.
Worker goroutines dequeue the highest-urgency task from the heap upon acquiring an execution slot from the bounded channel (`activeSlots chan struct{}`).

### 4.2. Token Bucket Rate Limiting
Client requests are throttled using a thread-safe token bucket:
- Capacity $C = \text{Burst}$
- Refill rate $r = \text{RPS}$ tokens/second
At time $t$:
$$T(t) = \min(C, T(t_{\text{last}}) + r \cdot (t - t_{\text{last}}))$$
If $T(t) \ge 1.0$, deduct 1 token and admit; otherwise return HTTP 429 Too Many Requests.

---

## 5. Offline Oracle Research Baseline
The offline oracle serves as an upper-bound empirical baseline. For any evaluation prompt $r$, the oracle evaluates the post-hoc measured correctness and latency of all candidate models and selects:
$$m^*_{\text{oracle}} = \arg\max_{m \in \mathcal{M}} \left[ \text{Correctness}_{\text{actual}}(m, r) - 0.4 \tilde{\mathcal{C}}(m, r) \right]$$
This upper bound demonstrates theoretical peak efficiency if quality prediction were 100% deterministic.
