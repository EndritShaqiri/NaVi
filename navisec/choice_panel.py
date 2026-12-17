"""Run the independent, fixed-choice, no-generation Navi comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from navisec.choice_panel_data import LETTERS, TARGET
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_sft import BASE_MODEL, BASE_REVISION


DATASET = "tinyBenchmarks/tinyMMLU"
DATA_REVISION = "8b1ea8c109cab33f5ce95095e5c9c6fc1397567e"
DATA_FILE = "all/test-00000-of-00001.parquet"
TASKS = ("defensive_cti_mcq", "tiny_mmlu")
MODELS = {"qwen": BASE_MODEL, "foundation": "fdtn-ai/Foundation-Sec-8B-Instruct",
          "llama": "meta-llama/Llama-3.1-8B-Instruct"}
PROTOCOL = "zero-shot next-token logits restricted to bare A/B/C/D; BF16; native chat template"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prompt_for(row: dict) -> str:
    return ("Choose the single best answer. Reply with exactly one letter: A, B, C, or D.\n\n"
            + row["question_text"] + "\n\n"
            + "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"])))


def checked_rows(rows: list[dict]) -> list[dict]:
    if Counter(row["task"] for row in rows) != Counter(dict.fromkeys(TASKS, TARGET)):
        raise ValueError("Expected exactly 100 items for each of two fixed tasks")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question ID")
    for row in rows:
        if set(row) - {"id", "task", "question_text", "choices", "answer", "source_url", "subject"}:
            raise ValueError("Unexpected question fields")
        if (row["answer"] not in set(LETTERS) or not row["question_text"].strip()
                or len(row["choices"]) != 4 or not all(choice.strip() for choice in row["choices"])):
            raise ValueError(f"Invalid item {row['id']}")
    return rows


def classify(logits: list[float]) -> str:
    if len(logits) != 4 or not all(math.isfinite(x) for x in logits):
        raise ValueError("Expected four finite option scores")
    return LETTERS[max(range(4), key=logits.__getitem__)]


def sniff_access(repo: str) -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    try:
        revision = HfApi().model_info(repo).sha
        if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"Could not resolve a pinned revision for {repo}")
        hf_hub_download(repo, "model.safetensors.index.json", revision=revision, etag_timeout=15)
        return {"repo": repo, "revision": revision, "available": True}
    except HfHubHTTPError as exc:
        gated = isinstance(exc, GatedRepoError) or (
            exc.response is not None and exc.response.status_code in {401, 403})
        return {"repo": repo, "available": False, "reason": "access restricted" if gated
                else f"Hub preflight failed: {type(exc).__name__}"}
    except (OSError, RuntimeError) as exc:
        return {"repo": repo, "available": False, "reason": f"Hub preflight failed: {type(exc).__name__}"}


def prepare(bundle: Path, adapter: Path, repair: Path) -> None:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    frozen = bundle / "plan.json"
    if frozen.exists():
        raise ValueError("Plan already frozen")
    cti_file = bundle / "cti.jsonl"
    cti = read_json(bundle / "cti_manifest.json")
    if sha256_file(cti_file) != cti["cti_sha256"]:
        raise ValueError("Frozen defensive CTI fingerprint mismatch")
    cti_rows = read_jsonl(cti_file)
    if [row["id"] for row in cti_rows] != cti["selected_ids"]:
        raise ValueError("Frozen CTI IDs differ from manifest")
    train_path = repair / "stages/train.json"
    comparison_path = repair / "development/comparison.json"
    train = read_json(train_path)
    if train["status"] != "completed" or read_json(comparison_path)["status"] != "failed":
        raise ValueError("Expected the preserved, unpromoted repair v1 checkpoint")
    if adapter.resolve() != (repair / "sft/final_adapter").resolve():
        raise ValueError("Adapter path is not the preserved repair v1 adapter")
    adapter_digest = adapter_fingerprint(adapter)
    if not adapter_digest:
        raise ValueError("No repair adapter fingerprint")
    public_path = Path(hf_hub_download(DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REVISION))
    general = pq.read_table(public_path, columns=["question", "choices", "answer", "subject"]).to_pylist()
    all_rows = checked_rows(cti_rows + [
        {"id": f"tiny_mmlu:{i:03d}", "task": "tiny_mmlu", "question_text": row["question"].strip(),
         "choices": [choice.strip() for choice in row["choices"]], "answer": LETTERS[row["answer"]],
         "subject": row["subject"]}
        for i, row in enumerate(general)
    ])
    data_path = bundle / "questions.jsonl"
    write_jsonl(data_path, all_rows)
    models = {"qwen": {"repo": BASE_MODEL, "revision": BASE_REVISION, "available": True}}
    for arm in ("foundation", "llama"):
        models[arm] = sniff_access(MODELS[arm])
    plan = {"format": "navi-choice-panel-v1", "protocol": PROTOCOL, "models": models,
            "adapter": str(adapter.resolve()), "adapter_sha256": adapter_digest,
            "train_receipt_sha256": sha256_file(train_path),
            "original_comparison_sha256": sha256_file(comparison_path),
            "questions_sha256": sha256_file(data_path),
            "tiny_mmlu": {"repo": DATASET, "revision": DATA_REVISION,
                          "file_sha256": sha256_file(public_path), "metric": "unweighted subset accuracy"},
            "cti_manifest_sha256": sha256_file(bundle / "cti_manifest.json"),
            "script_sha256": sha256_file(Path(__file__).resolve())}
    write_json(frozen, plan)
    print(json.dumps({"plan_sha256": sha256_file(frozen), "rows": len(all_rows), "models": models}, indent=2))


def score_model(model, tokenizer, rows: list[dict], qwen: bool) -> tuple[list[dict], dict]:
    import torch

    letter_ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1 or tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != letter:
            raise ValueError(f"Tokenizer does not represent bare {letter} as one token")
        letter_ids.extend(tokens)
    if len(set(letter_ids)) != 4:
        raise ValueError("Ambiguous label tokens")
    labels = torch.tensor(letter_ids, device="cuda")

    def infer(row: dict) -> dict:
        kwargs = {"enable_thinking": False} if qwen else {}
        encoding = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_for(row)}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt", **kwargs,
        )
        ids = encoding["input_ids"].to("cuda")
        if ids.shape[-1] > 2048:
            raise ValueError(f"Prompt exceeds 2048 input tokens: {row['id']}")
        attention = encoding["attention_mask"].to("cuda")
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=attention, use_cache=False,
                           logits_to_keep=1).logits
            scores = logits[0, -1].index_select(0, labels).float().cpu().tolist()
        return {"id": row["id"], "task": row["task"], "answer": row["answer"],
                "prediction": classify(scores), "scores": scores,
                "prompt_sha256": hashlib.sha256(prompt_for(row).encode()).hexdigest(),
                "input_tokens": int(ids.shape[-1])}

    smoke = {"id": "arithmetic-smoke", "task": "smoke", "question_text": "What is 2 + 2?",
             "choices": ["3", "4", "7", "10"], "answer": "B"}
    smoke_result = infer(smoke)
    if smoke_result["prediction"] != smoke["answer"]:
        raise RuntimeError("Arithmetic choice smoke failed; no benchmark predictions saved")
    predictions = []
    for row in rows:
        predictions.append(infer(row))
        if len(predictions) % 25 == 0:
            print(f"Scored {len(predictions)}/{len(rows)}", flush=True)
    return predictions, {"label_ids": letter_ids, "smoke": "passed"}


def run(bundle: Path, arm: str, output: Path, expected_plan: str) -> None:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    plan_file = bundle / "plan.json"
    if sha256_file(plan_file) != expected_plan:
        raise ValueError("Frozen plan fingerprint mismatch")
    plan = read_json(plan_file)
    data_path = bundle / "questions.jsonl"
    if sha256_file(data_path) != plan["questions_sha256"] or (
            sha256_file(Path(__file__).resolve()) != plan["script_sha256"]):
        raise ValueError("Frozen questions/scorer fingerprint mismatch")
    rows = checked_rows(read_jsonl(data_path))
    spec = plan["models"][arm]
    if not spec["available"]:
        raise ValueError(f"{arm} did not pass access preflight")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one BF16-capable assigned GPU")
    qwen = arm == "qwen"
    if qwen and adapter_fingerprint(Path(plan["adapter"])) != plan["adapter_sha256"]:
        raise ValueError("Repair v1 adapter fingerprint mismatch")
    output.mkdir(parents=True, exist_ok=True)
    expected = ["qwen", "navi"] if qwen else [arm]
    if any((output / name).exists() for name in expected):
        raise ValueError("An output arm already exists; refusing to overwrite")
    model_type = AutoModelForImageTextToText if qwen else AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=qwen)
    model = model_type.from_pretrained(spec["repo"], revision=spec["revision"], dtype=torch.bfloat16,
                                      local_files_only=qwen).to("cuda").eval()
    for name in expected:
        if name == "navi":
            model = PeftModel.from_pretrained(model, plan["adapter"]).eval()
        print(f"Scoring {name}: {spec['repo']} @ {spec['revision']}", flush=True)
        predictions, audit = score_model(model, tokenizer, rows, qwen)
        out = output / name
        out.mkdir()
        pred_path = out / "predictions.jsonl"
        write_jsonl(pred_path, predictions)
        summary = {"arm": name, "repo": spec["repo"], "revision": spec["revision"],
                   "adapter_sha256": plan["adapter_sha256"] if name == "navi" else None,
                   "plan_sha256": expected_plan, "questions_sha256": plan["questions_sha256"],
                   "predictions_sha256": sha256_file(pred_path), "protocol": PROTOCOL,
                   "gpu": torch.cuda.get_device_name(0), "job_id": os.environ.get("JOB_ID"),
                   "transformers": transformers.__version__, "torch": torch.__version__, **audit,
                   "tasks": {task: {"n": sum(p["task"] == task for p in predictions),
                                    "correct": sum(p["task"] == task and p["answer"] == p["prediction"]
                                                   for p in predictions)} for task in TASKS}}
        write_json(out / "summary.json", summary)
        print(json.dumps(summary["tasks"]), flush=True)


def compare(bundle: Path, output: Path) -> None:
    plan_file = bundle / "plan.json"
    plan = read_json(plan_file)
    data_path = bundle / "questions.jsonl"
    if sha256_file(data_path) != plan["questions_sha256"]:
        raise ValueError("Question fingerprint mismatch")
    rows = checked_rows(read_jsonl(data_path))
    verified = {}
    model_scores = {}
    for name in ("qwen", "navi", "foundation", "llama"):
        path = output / name / "summary.json"
        if not path.exists():
            continue
        summary = read_json(path)
        pred_path = path.with_name("predictions.jsonl")
        if (summary["arm"] != name or summary["plan_sha256"] != sha256_file(plan_file)
                or summary["predictions_sha256"] != sha256_file(pred_path)):
            raise ValueError(f"{name}: prediction/plan fingerprint mismatch")
        predictions = read_jsonl(pred_path)
        if len(predictions) != len(rows):
            raise ValueError(f"{name}: incomplete predictions")
        task_counts = {task: {"n": 0, "correct": 0} for task in TASKS}
        for pred, row in zip(predictions, rows, strict=True):
            if (any(pred[key] != row[key] for key in ("id", "task", "answer"))
                    or pred["prediction"] != classify(pred["scores"])
                    or pred["prompt_sha256"] != hashlib.sha256(prompt_for(row).encode()).hexdigest()):
                raise ValueError(f"{name}: scoring audit failed for {row['id']}")
            task_counts[row["task"]]["n"] += 1
            task_counts[row["task"]]["correct"] += pred["prediction"] == row["answer"]
        if task_counts != summary["tasks"]:
            raise ValueError(f"{name}: saved score does not match predictions")
        verified[name] = predictions
        model_scores[name] = task_counts
    paired = {}
    if {"qwen", "navi"} <= verified.keys():
        if all(a["scores"] == b["scores"] for a, b in zip(verified["qwen"], verified["navi"], strict=True)):
            raise ValueError("Every Navi option score equals parent; adapter comparison is not credible")
        for task in TASKS:
            pairs = Counter((a["prediction"] == a["answer"], b["prediction"] == b["answer"])
                            for a, b in zip(verified["qwen"], verified["navi"], strict=True)
                            if a["task"] == task)
            q_only, n_only = pairs[True, False], pairs[False, True]
            n = q_only + n_only
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(q_only, n_only) + 1)) / (2**n))
            paired[task] = {"qwen_only_correct": q_only, "navi_only_correct": n_only,
                            "both_correct": pairs[True, True], "neither_correct": pairs[False, False],
                            "navi_minus_qwen_correct": n_only - q_only, "exact_mcnemar_p": p}
    result = {"protocol": PROTOCOL, "models": model_scores, "qwen_navi_paired": paired,
              "missing": [name for name in ("qwen", "navi", "foundation", "llama") if name not in verified],
              "original_results_unchanged": True,
              "interpretation": "Subset accuracy, not original generation or evidence of format-following."}
    write_json(output / "comparison.json", result)
    print(json.dumps(result, indent=2))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    freeze = modes.add_parser("prepare")
    bench = modes.add_parser("run")
    audit = modes.add_parser("compare")
    for mode in (freeze, bench, audit):
        mode.add_argument("--bundle", type=Path, required=True)
    freeze.add_argument("--adapter", type=Path, required=True)
    freeze.add_argument("--repair", type=Path, required=True)
    for mode in (bench, audit):
        mode.add_argument("--output", type=Path, required=True)
    bench.add_argument("--arm", choices=MODELS, required=True)
    bench.add_argument("--plan-sha256", required=True)
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(args.bundle, args.adapter, args.repair)
    elif args.mode == "run":
        run(args.bundle, args.arm, args.output, args.plan_sha256)
    else:
        compare(args.bundle, args.output)


if __name__ == "__main__":
    main()
