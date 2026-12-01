"""
Fetches an independent held-out evaluation subset from public benchmark datasets:
- GSM8K (openai/gsm8k, MIT License) - mathematical reasoning
- AG News (fancyzhx/ag_news) - news topic classification
- SQuAD (rajpurkar/squad, CC BY-SA 4.0) - extractive question answering

Strictly excluded from training and threshold tuning.
"""

import os
import json
import urllib.request

OUT_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "data/external_public_test.json"))
AG_NEWS_LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "InferenceGate-Evaluator/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    samples = []

    # 1. GSM8K (20 samples from test split)
    print("Fetching GSM8K test split (20 samples)...")
    gsm_data = fetch_json("https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset=0&length=20")
    for idx, r in enumerate(gsm_data.get("rows", [])):
        row = r["row"]
        ans_raw = row["answer"]
        gt = ans_raw.split("####")[-1].strip() if "####" in ans_raw else ans_raw.strip()
        prompt = f"Solve this math problem step by step and end with the final numerical answer:\n{row['question']}"
        samples.append({
            "id": f"ext_gsm8k_{idx:02d}",
            "source_dataset": "openai/gsm8k",
            "license": "MIT",
            "category": "math_reasoning",
            "prompt": prompt,
            "ground_truth": gt,
            "char_length": len(prompt),
            "estimated_tokens": len(prompt) // 4 + 8,
        })

    # 2. AG News (20 samples from test split)
    print("Fetching AG News test split (20 samples)...")
    ag_data = fetch_json("https://datasets-server.huggingface.co/rows?dataset=fancyzhx/ag_news&config=default&split=test&offset=0&length=20")
    for idx, r in enumerate(ag_data.get("rows", [])):
        row = r["row"]
        label_str = AG_NEWS_LABELS.get(row["label"], "World")
        prompt = (
            "Classify the following news article into exactly one of these four categories: "
            "[World, Sports, Business, Sci/Tech]. Reply with only the category name.\n\n"
            f"Article: {row['text']}"
        )
        samples.append({
            "id": f"ext_agnews_{idx:02d}",
            "source_dataset": "fancyzhx/ag_news",
            "license": "Custom / Research",
            "category": "classification",
            "prompt": prompt,
            "ground_truth": label_str,
            "char_length": len(prompt),
            "estimated_tokens": len(prompt) // 4 + 8,
        })

    # 3. SQuAD (20 samples from validation split)
    print("Fetching SQuAD validation split (20 samples)...")
    squad_data = fetch_json("https://datasets-server.huggingface.co/rows?dataset=rajpurkar/squad&config=plain_text&split=validation&offset=0&length=20")
    for idx, r in enumerate(squad_data.get("rows", [])):
        row = r["row"]
        answers = row.get("answers", {}).get("text", [])
        gt = answers[0] if answers else ""
        context_trunc = row["context"][:600]
        prompt = (
            "Answer the question concisely using only the provided context.\n\n"
            f"Context: {context_trunc}\n\nQuestion: {row['question']}"
        )
        samples.append({
            "id": f"ext_squad_{idx:02d}",
            "source_dataset": "rajpurkar/squad",
            "license": "CC BY-SA 4.0",
            "category": "question_answering",
            "prompt": prompt,
            "ground_truth": gt,
            "char_length": len(prompt),
            "estimated_tokens": len(prompt) // 4 + 8,
        })

    with open(OUT_FILE, "w") as f:
        json.dump(samples, f, indent=2)

    print(f"Saved {len(samples)} external public benchmark samples to {OUT_FILE}")


if __name__ == "__main__":
    main()
