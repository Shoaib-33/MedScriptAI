import argparse
import csv
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from rouge_score import rouge_scorer
from bert_score import score as bert_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = Path(__file__).resolve().parent

load_dotenv(BACKEND_DIR / ".env")

DEFAULT_API_URL = "http://localhost:8080/chat"
DEFAULT_DATA_PATH = PROJECT_ROOT / "eval_data" / "sample_eval.jsonl"
DEFAULT_OUT_PATH = PROJECT_ROOT / "eval_results.jsonl"
DEFAULT_CSV_PATH = PROJECT_ROOT / "eval_results.csv"


JUDGE_SYSTEM_PROMPT = """You are a strict medical QA evaluator. Compare the model answer to the reference answer.
Score only factual correctness and faithfulness to the reference.
Do not reward extra medical facts that are absent from the reference.
Return only JSON with keys score and rationale.
score must be an integer from 1 to 5:
1 = incorrect or mostly unrelated
2 = partially correct with major omissions or unsupported additions
3 = mostly correct but has important omissions or additions
4 = correct with minor wording/detail differences
5 = fully correct and faithful to the reference
"""


JUDGE_USER_TEMPLATE = """Question:
{question}

Reference answer:
{reference}

Model answer:
{prediction}

Return JSON only.
"""


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "question" not in row or "reference" not in row:
                raise ValueError(f"Line {line_number} must include question and reference")
            rows.append({"question": row["question"], "reference": row["reference"]})
    return rows


def get_prediction(api_url: str, question: str) -> str:
    response = requests.post(api_url, json={"question": question}, timeout=180)
    response.raise_for_status()
    data = response.json()
    return data["answer"]


def compute_rouge_l(reference: str, prediction: str) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)["rougeL"]
    return {
        "rouge_l_precision": scores.precision,
        "rouge_l_recall": scores.recall,
        "rouge_l_f1": scores.fmeasure,
    }


def extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def judge_answer(question: str, reference: str, prediction: str) -> dict[str, Any]:
    judge_url = os.getenv("JUDGE_URL") or os.getenv("VLLM_URL")
    judge_api_key = os.getenv("JUDGE_API_KEY") or os.getenv("VLLM_API_KEY")
    judge_model = os.getenv("JUDGE_MODEL") or os.getenv("MODEL_NAME", "medscriptai")

    if not judge_url:
        return {"judge_score": None, "judge_rationale": "Skipped: JUDGE_URL or VLLM_URL is not set."}

    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": JUDGE_USER_TEMPLATE.format(
                    question=question,
                    reference=reference,
                    prediction=prediction,
                ),
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 250,
    }

    headers = {"Content-Type": "application/json"}
    if judge_api_key:
        headers["Authorization"] = f"Bearer {judge_api_key}"

    try:
        response = requests.post(judge_url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = extract_json(content)
        return {
            "judge_score": int(parsed.get("score")),
            "judge_rationale": str(parsed.get("rationale", "")),
        }
    except Exception as exc:
        return {"judge_score": None, "judge_rationale": f"Judge failed: {exc}"}


def mean(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return statistics.mean(clean)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MedScriptAI answers.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="JSONL file with question and reference fields.")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="MedScriptAI /chat endpoint.")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Output JSONL path.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV_PATH), help="Output CSV path.")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-a-judge.")
    parser.add_argument("--skip-bertscore", action="store_true", help="Skip BERTScore.")
    parser.add_argument("--bertscore-model", default=os.getenv("BERTSCORE_MODEL", "distilbert-base-uncased"))
    args = parser.parse_args()

    examples = load_jsonl(Path(args.data))
    results = []

    print(f"Loaded {len(examples)} examples from {args.data}")
    for index, example in enumerate(examples, start=1):
        question = example["question"]
        reference = example["reference"]
        print(f"[{index}/{len(examples)}] {question}")

        prediction = get_prediction(args.api_url, question)
        row: dict[str, Any] = {
            "question": question,
            "reference": reference,
            "prediction": prediction,
        }
        row.update(compute_rouge_l(reference, prediction))

        if not args.skip_judge:
            row.update(judge_answer(question, reference, prediction))

        results.append(row)

    if not args.skip_bertscore:
        predictions = [row["prediction"] for row in results]
        references = [row["reference"] for row in results]
        precision, recall, f1 = bert_score(
            predictions,
            references,
            lang="en",
            model_type=args.bertscore_model,
            verbose=True,
        )
        for row, p, r, f in zip(results, precision.tolist(), recall.tolist(), f1.tolist()):
            row["bertscore_precision"] = p
            row["bertscore_recall"] = r
            row["bertscore_f1"] = f

    summary = {
        "num_examples": len(results),
        "avg_rouge_l_f1": mean([row.get("rouge_l_f1") for row in results]),
        "avg_bertscore_f1": mean([row.get("bertscore_f1") for row in results]),
        "avg_judge_score": mean([row.get("judge_score") for row in results]),
    }

    write_jsonl(Path(args.out), results)
    write_csv(Path(args.csv), results)

    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.out} and {args.csv}")


if __name__ == "__main__":
    main()


