# Security Policy — InferenceGate

## 1. Intended Deployment Environment
InferenceGate's default configuration is intended for **local development, research, and single-user experimentation** on Apple Silicon macOS machines. By default:
- All services (`gateway`, `mlx_provider`, `router_service`) bind strictly to `127.0.0.1` (localhost).
- Optional supporting services in `docker-compose.yml` bind to `127.0.0.1` only.
- If exposing the gateway beyond localhost, you **must** set `GATEWAY_API_KEY`, configure `CORS_ALLOW_ORIGIN`, and place the gateway behind a TLS-terminating reverse proxy.

## 2. Credential Handling
- **No Hardcoded Secrets**: All API keys and service passwords are loaded from environment variables (see `.env.example`).
- **Local-Only Operation**: The platform operates fully offline/locally without any external cloud API credentials.
- **Bearer Authentication**: Setting `GATEWAY_API_KEY` enables constant-time Bearer token validation (`crypto/subtle.ConstantTimeCompare`) on `/v1/*`, `/api/v1/*`, and `/metrics`.

## 3. Privacy Guarantees & Limitations
- **Strict Local-Only Enforcement**: Setting `"require_local": true` in a request policy excludes all external/cloud candidates across every routing strategy and fallback path.
- **Prompt & Response Logging**: Raw prompts and model responses are **not** written to gateway audit logs by default; only a truncated SHA-256 hash (`prompt_hash`) is recorded for request correlation.
  - *Note*: SHA-256 hashing of low-entropy or predictable prompts is **not** complete cryptographic anonymization and should not be treated as formal differential privacy.
- **Prometheus Metrics**: Metric labels record only model IDs and routing strategy names—never prompt text or user identifiers.

## 4. Generated-Code Execution Security
- In `ml/evaluation/empirical_evaluator.py`, execution of LLM-generated Python code is **disabled by default** (only AST syntax parsing is performed).
- Executing untrusted LLM-generated code requires opting in explicitly via `INFERENCEGATE_ALLOW_UNSAFE_CODE_EXEC=1`. Even with `env={}`, `RLIMIT_CPU`, `RLIMIT_NPROC=0`, and a 2-second timeout, a Python `subprocess` is **not** a complete OS-level security sandbox (no chroot/container filesystem isolation). Never enable this flag on untrusted inputs outside a disposable container/VM.

## 5. Trusted ML Artifacts & Models
- **Joblib / Pickle Deserialization**: `ml/router_service.py` loads serialized `scikit-learn` models (`ml/artifacts/*.joblib`). Python `pickle`/`joblib` deserialization can execute arbitrary code if fed malicious files. Only load `.joblib` artifacts generated locally by your own training scripts or from verified, trusted sources.
- **Model Weights**: Local MLX weights are fetched from `mlx-community` on Hugging Face without `trust_remote_code=True`.

## 6. Known Security Limitations
- The embedded dashboard loads Tailwind CSS, Chart.js, and FontAwesome from public CDNs (`cdn.tailwindcss.com`, `cdn.jsdelivr.net`, `cdnjs.cloudflare.com`) for zero-build local convenience; for air-gapped or high-security deployments, vendor these assets locally.
- Rate limiting uses an in-memory per-IP token bucket (`RemoteAddr`); behind a reverse proxy, ensure trusted proxy headers are handled appropriately.

## 7. Reporting a Vulnerability
Please report security issues privately via GitHub Security Advisories or by opening a minimal non-sensitive issue requesting private contact before disclosing exploit details.
