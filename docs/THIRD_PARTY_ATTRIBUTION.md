# Third-Party Attributions & Research References

InferenceGate builds upon, acknowledges, and cites foundational research and open-source infrastructure projects in machine learning systems:

### 1. RouteLLM (LMSYS Org)
- **Paper**: Ong et al., *"RouteLLM: Learning to Route LLMs with Preference Data"*, arXiv:2406.18665 (2024).
- **Attribution**: Informed our formulation of preference-based routing and strong-vs-weak model trade-offs. InferenceGate extends this by adding multi-objective hardware constraints (unified memory limits, Metal GPU profiling, and latency deadlines).

### 2. FrugalGPT (Stanford University)
- **Paper**: Chen et al., *"FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance"*, arXiv:2305.05176 (2023).
- **Attribution**: Inspired our cost-quality cascading and Pareto frontier evaluation methodology.

### 3. Apple MLX & MLX-LM
- **Repository**: https://github.com/ml-explore/mlx
- **Attribution**: Provides the underlying Metal GPU acceleration kernels and quantized matrix multiplications for Apple Silicon ARM64 architecture.

### 4. LiteLLM
- **Repository**: https://github.com/BerriAI/litellm
- **Attribution**: Serves as an architectural baseline for unified OpenAI-compatible provider abstraction.

### 5. Prometheus & Grafana
- **Attribution**: Industry-standard metric exposition formats and visualization tooling utilized in our telemetry pipeline.
