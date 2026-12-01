# Third-Party Attributions, Licenses & Research References

InferenceGate builds upon, cites, and respects the licensing terms of the following open-source projects, models, datasets, and research papers:

---

## 1. Research References
- **RouteLLM** (LMSYS Org): Ong et al., *"RouteLLM: Learning to Route LLMs with Preference Data"*, arXiv:2406.18665 (2024). Informed preference-based routing and strong-vs-weak model trade-off baselines.
- **FrugalGPT** (Stanford University): Chen et al., *"FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance"*, arXiv:2305.05176 (2023). Inspired cost-quality cascading and Pareto frontier evaluation.
- **LiteLLM** (BerriAI, MIT License): Architectural reference for unified OpenAI-compatible provider abstraction.

---

## 2. Software Frameworks & Libraries
- **Apple MLX & MLX-LM** (`ml-explore/mlx`, MIT License): Metal GPU array framework and quantized LLM inference runtime for Apple Silicon.
- **Go Standard Library** (BSD-3-Clause License): Powers the API gateway, concurrency primitives, and HTTP/SSE server.
- **Scikit-learn** (BSD-3-Clause License), **NumPy** (BSD-3-Clause), **Pandas** (BSD-3-Clause), **FastAPI** (MIT), **Uvicorn** (BSD-3-Clause), **psutil** (BSD-3-Clause).
- **Frontend CDN Libraries** (loaded at runtime in `dashboard/public/index.html`):
  - **Tailwind CSS** (MIT License)
  - **Chart.js** (MIT License)
  - **Font Awesome Free** (CC BY 4.0 / SIL OFL / MIT)

---

## 3. Pretrained Model Weights (Not Redistributed)
InferenceGate does **not** redistribute model weights in this repository. Users download weights directly from Hugging Face at runtime:
- **Qwen2.5-0.5B-Instruct** & **Qwen2.5-1.5B-Instruct** (`Qwen` / `mlx-community` 4-bit and 8-bit MLX conversions): Licensed under **Apache License 2.0**.

---

## 4. Public Benchmark Datasets (`ml/datasets/data/external_public_test.json`)
A small 60-prompt held-out evaluation slice (20 rows per dataset) is included strictly for reproducible benchmark evaluation:
- **GSM8K** (`openai/gsm8k`): MIT License.
- **AG News** (`fancyzhx/ag_news`): Standard non-commercial research benchmark corpus.
- **SQuAD v1.1** (`rajpurkar/squad`): **CC BY-SA 4.0** License (attributed to Rajpurkar et al., Stanford University; any redistribution of SQuAD-derived evaluation slices remains subject to CC BY-SA 4.0).
