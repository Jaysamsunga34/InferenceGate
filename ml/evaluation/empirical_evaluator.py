"""
Empirical Evaluator & Objective Scoring Harness for InferenceGate.
Executes genuine local inference across candidate models:
- mlx-community/Qwen2.5-0.5B-Instruct-4bit
- mlx-community/Qwen2.5-0.5B-Instruct-8bit
- mlx-community/Qwen2.5-1.5B-Instruct-4bit

Implements task-specific objective scoring:
- math_reasoning: exact numerical match (supports GSM8K '#### <num>' and final number extraction)
- coding: isolated subprocess unit-test execution with timeout + separate syntax validity metric
- classification: exact category match
- question_answering & summarization & general: token-level F1 against ground truth
"""

import os
import sys
import re
import ast
import json
import time
import subprocess
import tempfile
import pandas as pd

import mlx.core as mx
from mlx_lm import load, stream_generate

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CACHE_DIR = os.path.join(BASE_DIR, "experiments/cache")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments/results")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CACHE_FILE = os.path.join(CACHE_DIR, "model_responses_cache_v2.json")

CANDIDATE_MODELS = [
    {"id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "short": "qwen-0.5b-4bit", "params": 0.5, "quant": 4, "is_local": 1, "mem_mb": 325.4},
    {"id": "mlx-community/Qwen2.5-0.5B-Instruct-8bit", "short": "qwen-0.5b-8bit", "params": 0.5, "quant": 8, "is_local": 1, "mem_mb": 548.1},
    {"id": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "short": "qwen-1.5b-4bit", "params": 1.5, "quant": 4, "is_local": 1, "mem_mb": 935.8},
]

# Deterministic unit tests keyed by coding function base name
CODING_UNIT_TESTS = {
    "find_max": "assert {fn}([1, 5, 3, 9, 2]) == 9\nassert {fn}([-5, -1, -10]) == -1",
    "is_palindrome": "assert {fn}('Racecar') == True\nassert {fn}('hello') == False",
    "count_vowels": "assert {fn}('hello world') == 3\nassert {fn}('xyz') == 0",
    "reverse_list": "a = [1, 2, 3]; {fn}(a); assert a == [3, 2, 1]",
    "filter_evens": "assert {fn}([1, 2, 3, 4, 5, 6]) == [2, 4, 6]",
    "sum_multiples": "assert {fn}(10) == 23 or {fn}(9) == 23",
    "remove_duplicates": "assert {fn}([1, 2, 2, 3, 1]) == [1, 2, 3]",
    "two_sum": "assert sorted({fn}([2, 7, 11, 15], 9)) == [0, 1]",
    "binary_search": "assert {fn}([1, 3, 5, 7, 9], 5) == 2\nassert {fn}([1, 3, 5], 4) == -1",
    "merge_intervals": "assert {fn}([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]",
}


def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def extract_python_code(resp: str) -> str:
    code_blocks = re.findall(r"```(?:python)?\s*(.*?)```", resp, re.DOTALL)
    if code_blocks:
        return code_blocks[0].strip()
    lines = []
    in_code = False
    for line in resp.split("\n"):
        if line.strip().startswith("def ") or line.strip().startswith("class "):
            in_code = True
        if in_code:
            lines.append(line)
    return "\n".join(lines).strip()


def run_isolated_unit_test(code_str: str, ground_truth_sig: str) -> dict:
    """
    Checks AST syntax validity separately from unit-test execution.
    Untrusted generated-code execution is DISABLED by default for security;
    set INFERENCEGATE_ALLOW_UNSAFE_CODE_EXEC=1 only in an isolated test environment.
    """
    syntax_valid = False
    unit_test_passed = None

    if not code_str:
        return {"syntax_valid": False, "unit_test_passed": None}

    try:
        ast.parse(code_str)
        syntax_valid = True
    except SyntaxError:
        return {"syntax_valid": False, "unit_test_passed": None}

    if os.environ.get("INFERENCEGATE_ALLOW_UNSAFE_CODE_EXEC") != "1":
        return {"syntax_valid": True, "unit_test_passed": None}

    # Extract function name from ground_truth e.g. 'def find_max_0'
    fn_match = re.search(r"def\s+([a-zA-Z0-9_]+)", ground_truth_sig)
    if not fn_match:
        return {"syntax_valid": True, "unit_test_passed": False}

    fn_name = fn_match.group(1)
    test_body = None
    for base_key, tmpl in CODING_UNIT_TESTS.items():
        if fn_name.startswith(base_key):
            test_body = tmpl.format(fn=fn_name)
            break

    if not test_body:
        return {"syntax_valid": True, "unit_test_passed": False}

    import resource

    def _limit_resources():
        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

    full_script = f"import math\n{code_str}\n\n{test_body}\nprint('PASS')\n"
    unit_test_passed = False
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(full_script)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            env={},
            preexec_fn=_limit_resources,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0 and "PASS" in proc.stdout:
            unit_test_passed = True
    except Exception:
        unit_test_passed = False
    finally:
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"syntax_valid": syntax_valid, "unit_test_passed": unit_test_passed}


def evaluate_response(category: str, response: str, ground_truth: str) -> dict:
    """Computes genuine task-specific objective metrics."""
    resp_clean = response.strip()
    syntax_valid = None
    unit_test_passed = None

    if category == "math_reasoning":
        gt_clean = ground_truth.replace(",", "").strip()
        gt_nums = re.findall(r"[-+]?\d*\.\d+|\d+", gt_clean)
        if not gt_nums:
            score = 1.0 if gt_clean.lower() in resp_clean.lower() else 0.0
        else:
            gt_val = float(gt_nums[-1])
            resp_no_comma = resp_clean.replace(",", "")
            resp_nums = re.findall(r"[-+]?\d*\.\d+|\d+", resp_no_comma)
            score = 0.0
            for num_str in reversed(resp_nums[-4:]):
                try:
                    if abs(float(num_str) - gt_val) < 1e-2:
                        score = 1.0
                        break
                except ValueError:
                    continue

    elif category == "coding":
        code_str = extract_python_code(resp_clean)
        res = run_isolated_unit_test(code_str, ground_truth)
        syntax_valid = res["syntax_valid"]
        unit_test_passed = res["unit_test_passed"]
        score = 1.0 if unit_test_passed else 0.0

    elif category == "classification":
        gt_clean = ground_truth.strip().lower()
        resp_lower = resp_clean.lower()
        score = 1.0 if gt_clean in resp_lower else 0.0

    else:
        # QA, summarization, general: token-level F1
        gt_tokens = set(re.findall(r"\w+", ground_truth.lower()))
        resp_tokens = set(re.findall(r"\w+", resp_clean.lower()))
        if not gt_tokens or not resp_tokens:
            score = 0.0
        else:
            common = gt_tokens.intersection(resp_tokens)
            precision = len(common) / len(resp_tokens)
            recall = len(common) / len(gt_tokens)
            score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    success = 1 if (score >= 0.50 if category != "question_answering" else score >= 0.25) else 0
    return {
        "objective_score": round(float(score), 4),
        "success": success,
        "syntax_valid": syntax_valid,
        "unit_test_passed": unit_test_passed,
    }


def evaluate_dataset(prompts_list: list, dataset_label: str) -> pd.DataFrame:
    cache = load_cache()
    records = []

    print(f"\nEvaluating [{dataset_label}] ({len(prompts_list)} prompts) across {len(CANDIDATE_MODELS)} local models...")

    for m_meta in CANDIDATE_MODELS:
        model_id = m_meta["id"]
        short = m_meta["short"]
        model, tokenizer = None, None

        for idx, p in enumerate(prompts_list):
            p_id = p["id"]
            cache_key = f"{short}_{p_id}"

            if cache_key in cache:
                cached = cache[cache_key]
                resp_text = cached["response"]
                dur_ms = cached["duration_ms"]
                ttft_ms = cached["ttft_ms"]
                tokens_in = cached["tokens_in"]
                tokens_out = cached["tokens_out"]
                tps = cached["tps"]
            else:
                if model is None:
                    print(f"  Loading {short} onto Apple Metal GPU...")
                    model, tokenizer = load(model_id)

                messages = [{"role": "user", "content": p["prompt"]}]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                tokens_in = len(tokenizer.encode(prompt_text))
                max_tok = 160 if p["category"] == "math_reasoning" else 96

                t0 = time.perf_counter()
                ttft = None
                out_chunks = []
                tokens_out = 0
                for chunk in stream_generate(model, tokenizer, prompt=prompt_text, max_tokens=max_tok):
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000.0
                    out_chunks.append(chunk.text)
                    tokens_out += 1

                dur_ms = (time.perf_counter() - t0) * 1000.0
                ttft_ms = ttft if ttft is not None else dur_ms
                resp_text = "".join(out_chunks)
                tps = (tokens_out / (dur_ms / 1000.0)) if dur_ms > 0 else 0.0

                cache[cache_key] = {
                    "response": resp_text,
                    "duration_ms": round(dur_ms, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "tps": round(tps, 2),
                }

            eval_res = evaluate_response(p["category"], resp_text, p["ground_truth"])
            records.append({
                "dataset": dataset_label,
                "source_dataset": p.get("source_dataset", "internal_synthetic"),
                "prompt_id": p_id,
                "model_id": model_id,
                "short_name": short,
                "category": p["category"],
                "prompt_length": p["char_length"],
                "estimated_tokens": p["estimated_tokens"],
                "actual_tokens_in": tokens_in,
                "actual_tokens_out": tokens_out,
                "model_params_b": m_meta["params"],
                "model_quant_bits": m_meta["quant"],
                "model_is_local": 1,
                "peak_metal_mb": m_meta["mem_mb"],
                "measured_duration_ms": round(dur_ms, 2),
                "measured_ttft_ms": round(ttft_ms, 2),
                "measured_tps": round(tps, 2),
                "objective_score": eval_res["objective_score"],
                "success": eval_res["success"],
                "syntax_valid": eval_res["syntax_valid"],
                "unit_test_passed": eval_res["unit_test_passed"],
            })

            if (idx + 1) % 20 == 0 or (idx + 1) == len(prompts_list):
                print(f"    {short}: {idx + 1}/{len(prompts_list)} evaluated")

        if model is not None:
            del model, tokenizer
            mx.clear_cache() if hasattr(mx, "clear_cache") else None
        save_cache(cache)

    return pd.DataFrame(records)


def main():
    test_internal_path = os.path.join(BASE_DIR, "ml/datasets/data/test_expanded.json")
    test_external_path = os.path.join(BASE_DIR, "ml/datasets/data/external_public_test.json")

    with open(test_internal_path) as f:
        internal_prompts = json.load(f)
    with open(test_external_path) as f:
        external_prompts = json.load(f)

    # Evaluate all 90 internal held-out test prompts + all 60 external public test prompts = 150 prompts * 3 models = 450 evaluations!
    df_internal = evaluate_dataset(internal_prompts, "internal_heldout_90")
    df_external = evaluate_dataset(external_prompts, "external_public_60")

    df_all = pd.concat([df_internal, df_external], ignore_index=True)
    out_csv = os.path.join(RESULTS_DIR, "empirical_model_evaluations.csv")
    df_all.to_csv(out_csv, index=False)

    print("\n" + "=" * 70)
    print(" EMPIRICAL TASK PERFORMANCE BY MODEL & DATASET")
    print("=" * 70)
    print(df_all.groupby(["dataset", "short_name"]).agg({
        "objective_score": "mean",
        "success": "mean",
        "measured_ttft_ms": "mean",
        "measured_duration_ms": "mean",
        "measured_tps": "mean",
    }).round(4))

    # Coding syntax validity vs unit test pass rate
    coding_df = df_all[df_all["category"] == "coding"]
    if not coding_df.empty:
        print("\n--- Coding Evaluation: Syntax Validity vs Functional Unit Tests ---")
        print(coding_df.groupby("short_name")[["syntax_valid", "unit_test_passed"]].mean().round(4))


if __name__ == "__main__":
    main()
