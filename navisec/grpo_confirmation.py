"""Lock and compare Qwen, Navi v3, GRPO, and Foundation-Sec-8B on identical items."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from navisec.choice_panel import classify, prompt_for, sniff_access, write_json, DATASET, DATA_REVISION, DATA_FILE
from navisec.evaluate import adapter_fingerprint, completed_tokens
from navisec.generate_verified import write_jsonl
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_grpo import SFT_SHA, inputs
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions
from navisec.v3_baseline import (MMLU_REPO, MMLU_REVISION, audit_predictions, checked, literal_key,
    generation_counts, generation_label, paired, select_mmlu, summarize)
from navisec.v3_confirmation import select_confirmation_cti, verdict
from navisec.v3_experiment import baseline_inputs, load

FOUNDATION = "fdtn-ai/Foundation-Sec-8B"
COUNTS = {"defensive_cti_mcq": 200, "mmlu_confirmation": 1140,
          "legacy_defensive_cti_mcq": 100, "legacy_tiny_mmlu": 100}
SFT_DATA = {"d106b6613aa64baa26d642eddff1b363fb77a9ac2b4904467075a4b8c167a1cf",
            "686c543de3840e40a2a54ca3b63d5d4cc6ec5ffb4c9b9d059812291f82b2ad51"}


def plain_prompt(row):
    return prompt_for(row) + "\n\nAnswer:\n"


def lock(selection, bundle, train_sha, baseline, baseline_sha, adapter, prior_files, output):
    verify_payload(Path.cwd())
    if output.exists():
        raise ValueError("Final experiment already locked")
    baseline_inputs(baseline, baseline_sha)
    report = load(selection)
    if (report["status"] != "audited" or report["final_test_opened"]
            or report["baseline_plan_sha256"] != baseline_sha or report["training_manifest_sha256"] != train_sha
            or adapter_fingerprint(adapter) != SFT_SHA):
        raise ValueError("Invalid development selection or Navi v3 artifact")
    _, parts = inputs(bundle, train_sha)
    prior_hashes = set(load(baseline / "bundle/seed_manifest.json")["prior_sft_sha256"])
    if len(prior_files) != 6 or {sha256_file(p) for p in prior_files} != prior_hashes | SFT_DATA:
        raise ValueError("Must screen all six prior SFT train/dev files")
    foundation = sniff_access(FOUNDATION)
    if not foundation["available"]:
        raise RuntimeError("Foundation-Sec-8B access preflight failed; do not substitute another model")
    models = {
        "parent": {"repo": BASE_MODEL, "revision": BASE_REVISION, "adapter": None, "adapter_sha256": None, "prompt_mode": "qwen_native"},
        "navi_v3": {"repo": BASE_MODEL, "revision": BASE_REVISION, "adapter": str(adapter.resolve()), "adapter_sha256": SFT_SHA, "prompt_mode": "qwen_native"},
        "foundation_sec_8b": {"repo": FOUNDATION, "revision": foundation["revision"], "adapter": None, "adapter_sha256": None, "prompt_mode": "base_completion"}}
    if report["selected"] != "navi_v3":
        selected = report["candidates"][report["selected"]]
        if not selected["eligible"] or adapter_fingerprint(Path(selected["adapter"])) != selected["adapter_sha256"]:
            raise ValueError("Selected GRPO adapter changed or failed selection")
        models["navi_v3_grpo"] = {"repo": BASE_MODEL, "revision": BASE_REVISION,
            "adapter": selected["adapter"], "adapter_sha256": selected["adapter_sha256"], "prompt_mode": "qwen_native"}
    output.mkdir(parents=True)
    train_paths = list(prior_files)
    for split, rows in parts.items():
        path = output / f"grpo_{split}_screening.jsonl"
        write_jsonl(path, [{"id": r["id"], "messages": [*r["prompt"],
            {"role": "assistant", "content": r["answer"] + "\n" + r["evidence"]}]} for r in rows])
        train_paths.append(path)
    write_json(output / "lock.json", {"format": "navi_grpo_final_lock_v1", "models": models,
        "baseline": str(baseline.resolve()), "baseline_sha256": baseline_sha,
        "selection": str(selection.resolve()), "selection_sha256": sha256_file(selection),
        "grpo_bundle": str(bundle.resolve()), "grpo_manifest_sha256": train_sha,
        "training_inputs": {str(p.resolve()): sha256_file(p) for p in train_paths},
        "code_manifest_sha256": sha256_file(Path("payload_manifest.json")),
        "final_results_seen": False, "task_counts": COUNTS,
        "protocol": "BF16 zero-shot bare ABCD logits; native Qwen/no thinking; Foundation base Answer newline; greedy 32-token audit",
        "historical_panels": "legacy_* already exposed; descriptive only; tinyMMLU is not the 1140-item MMLU confirmation"})
    print(json.dumps({"lock_sha256": sha256_file(output / "lock.json"), "models": models}), flush=True)


def verify_lock(path, expected):
    verify_payload(Path.cwd())
    if sha256_file(path) != expected:
        raise ValueError("Lock fingerprint changed")
    spec = load(path)
    if (spec["format"] != "navi_grpo_final_lock_v1" or spec["final_results_seen"] or spec["task_counts"] != COUNTS
            or sha256_file(Path(spec["selection"])) != spec["selection_sha256"]
            or sha256_file(Path("payload_manifest.json")) != spec["code_manifest_sha256"]
            or len(spec["training_inputs"]) != 8
            or any(sha256_file(Path(p)) != h for p, h in spec["training_inputs"].items())):
        raise ValueError("Locked experiment inputs changed")
    inputs(Path(spec["grpo_bundle"]), spec["grpo_manifest_sha256"])
    for arm, m in spec["models"].items():
        if not re.fullmatch(r"[a-f0-9]{40}", m["revision"]):
            raise ValueError("Unpinned model")
        if m["adapter"] and adapter_fingerprint(Path(m["adapter"])) != m["adapter_sha256"]:
            raise ValueError("Locked adapter changed")
        if arm == "foundation_sec_8b" and (m["repo"] != FOUNDATION or m["prompt_mode"] != "base_completion"):
            raise ValueError("Wrong Foundation model or wrapper")
    return spec


def prepare(lock_path, lock_sha, raw_cti, legacy_cti, output):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import pyarrow.parquet as pq
    spec = verify_lock(lock_path, lock_sha)
    if output.exists():
        raise ValueError("Final data already frozen; no resampling")
    baseline = Path(spec["baseline"])
    _, development = baseline_inputs(baseline, spec["baseline_sha256"])
    train_files = [Path(p) for p in spec["training_inputs"]]
    cti = select_confirmation_cti(raw_cti, load(baseline / "bundle/confirmation_ids.json"), development, train_files)
    info = HfApi().dataset_info(MMLU_REPO, revision=MMLU_REVISION)
    if info.sha != MMLU_REVISION:
        raise ValueError("MMLU revision changed")
    names = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("all/test-") and s.rfilename.endswith(".parquet"))
    raw, hashes = [], {}
    for name in names:
        path = Path(hf_hub_download(MMLU_REPO, name, repo_type="dataset", revision=MMLU_REVISION))
        raw += [{**r, "source_split": "test"} for r in pq.read_table(path).to_pylist()]
        hashes[name] = sha256_file(path)
    protected = load(baseline / "bundle/tiny_stems.json")["stems"] + [r["question_text"] for r in development]
    general, audit = select_mmlu(raw, protected, train_files, per_subject=20,
                                 exclude_conflicts=True, preserve_symbols=True)
    for row in general:
        row["task"] = "mmlu_confirmation"
        row["id"] = row["id"].replace("mmlu_development:", "mmlu_confirmation:")
    legacy_manifest = load(legacy_cti.parent / "cti_manifest.json")
    if sha256_file(legacy_cti) != legacy_manifest["cti_sha256"]:
        raise ValueError("Historical CTI changed")
    historical = read_jsonl(legacy_cti)
    if [r["id"] for r in historical] != legacy_manifest["selected_ids"]:
        raise ValueError("Historical CTI IDs changed")
    for row in historical:
        row["id"] = "legacy:" + row["id"]
        row["task"] = "legacy_defensive_cti_mcq"
    tiny_path = Path(hf_hub_download(DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REVISION))
    tiny = [{"id": f"legacy_tiny:{i:03d}", "task": "legacy_tiny_mmlu", "question_text": r["question"].strip(),
             "choices": [s.strip() for s in r["choices"]], "answer": "ABCD"[r["answer"]], "subject": r["subject"]}
            for i, r in enumerate(pq.read_table(tiny_path).to_pylist())]
    rows = checked(cti + general + historical + tiny, choice_key=literal_key)
    if Counter(r["task"] for r in rows) != Counter(COUNTS) or audit["subjects"] != 57:
        raise ValueError("Incomplete final panels")
    m = spec["models"]["foundation_sec_8b"]
    snapshot_download(m["repo"], revision=m["revision"],
        allow_patterns=["*.json", "*.safetensors", "tokenizer.*", "*.jinja", "*.model", "LICENSE*", "README.md"])
    output.mkdir(parents=True)
    write_jsonl(output / "questions.jsonl", rows)
    write_json(output / "plan.json", {"lock": str(lock_path.resolve()), "lock_sha256": lock_sha,
        "questions_sha256": sha256_file(output / "questions.jsonl"), "task_counts": COUNTS,
        "mmlu_source_hashes": hashes, "mmlu_audit": audit, "tiny_sha256": sha256_file(tiny_path),
        "legacy_cti_sha256": sha256_file(legacy_cti), "final_results_seen": False})
    print(json.dumps({"plan_sha256": sha256_file(output / "plan.json"), "counts": COUNTS}), flush=True)


def verify_panel(folder, expected):
    if sha256_file(folder / "plan.json") != expected:
        raise ValueError("Final plan changed")
    plan = load(folder / "plan.json")
    spec = verify_lock(Path(plan["lock"]), plan["lock_sha256"])
    if sha256_file(folder / "questions.jsonl") != plan["questions_sha256"] or plan["final_results_seen"]:
        raise ValueError("Final questions changed")
    rows = checked(read_jsonl(folder / "questions.jsonl"), choice_key=literal_key)
    if Counter(r["task"] for r in rows) != Counter(COUNTS):
        raise ValueError("Incomplete panel")
    return plan, spec, rows


def score(folder, expected, arm, output, *, verifier=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    verify = verifier or verify_panel
    _, spec, rows = verify(folder, expected)
    if output.exists():
        raise ValueError("Preserve existing final outcomes")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Requires one BF16 GPU")
    m = spec["models"][arm]
    tokenizer = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"], local_files_only=True)
    cls = AutoModelForCausalLM if m["prompt_mode"] == "base_completion" else AutoModelForImageTextToText
    model = cls.from_pretrained(m["repo"], revision=m["revision"], dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    if m["adapter"]:
        model = PeftModel.from_pretrained(model, m["adapter"]).eval()
    labels = [tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"]
    if any(len(x) != 1 or tokenizer.decode(x) != c for x, c in zip(labels, "ABCD")) or len({x[0] for x in labels}) != 4:
        raise ValueError("Bare answer-token protocol unsupported")
    label_ids = torch.tensor([x[0] for x in labels], device="cuda")
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos if eos is not None else tokenizer.eos_token_id]
    predictions, generations = [], []
    smoke = {"id": "smoke", "task": "smoke", "question_text": "What is 2 + 2?", "choices": ["3", "4", "7", "10"], "answer": "B"}
    for row in [smoke, *rows]:
        if m["prompt_mode"] == "base_completion":
            encoding = tokenizer(plain_prompt(row), add_special_tokens=True, return_tensors="pt")
        else:
            encoding = tokenizer.apply_chat_template([{"role": "user", "content": prompt_for(row)}],
                add_generation_prompt=True, enable_thinking=False, tokenize=True, return_tensors="pt", return_dict=True)
        encoding = encoding.to("cuda")
        length = encoding["input_ids"].shape[-1]
        if length > 2048:
            raise ValueError("Final input exceeds fixed context budget")
        with torch.inference_mode():
            logits = model(**encoding, use_cache=False, logits_to_keep=1).logits
            scores = logits[0, -1].index_select(0, label_ids).float().cpu().tolist()
            output_ids = model.generate(**encoding, do_sample=False, max_new_tokens=32, use_cache=True,
                pad_token_id=tokenizer.eos_token_id)[0, length:].tolist()
        if row["id"] == "smoke":
            if classify(scores) != "B":
                raise RuntimeError("Arithmetic smoke failed before benchmark results")
            continue
        shared = {k: row[k] for k in ("id", "task", "answer")}
        shared["prompt_sha256"] = hashlib.sha256(prompt_for(row).encode()).hexdigest()
        shared["rendered_ids_sha256"] = hashlib.sha256(json.dumps(encoding["input_ids"][0].tolist()).encode()).hexdigest()
        predictions.append({**shared, "scores": scores, "prediction": classify(scores), "input_tokens": length})
        ids, truncated = completed_tokens(output_ids, eos, 32)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        generations.append({**shared, "response": text, "truncated": truncated, "output_tokens": len(ids),
                            "prediction": generation_label(text, truncated)})
        if len(predictions) % 25 == 0:
            print(f"{arm}: {len(predictions)}/{len(rows)}", flush=True)
    verify(folder, expected)
    output.mkdir(parents=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "generation.jsonl", generations)
    write_json(output / "summary.json", {"status": "completed", "arm": arm, "model": m, "plan_sha256": expected,
        "gpu": torch.cuda.get_device_name(0), "versions": environment_versions(), "job_id": os.environ.get("JOB_ID"),
        "tasks": summarize(predictions, rows), "free_generation": generation_counts(generations),
        "predictions_sha256": sha256_file(output / "predictions.jsonl"),
        "generation_sha256": sha256_file(output / "generation.jsonl")})


def read_arm(folder, expected, arm, model, rows):
    result = load(folder / "summary.json")
    if (result["status"] != "completed" or result["arm"] != arm or result["model"] != model or result["plan_sha256"] != expected):
        raise ValueError("Wrong final arm")
    for name in ("predictions", "generation"):
        if sha256_file(folder / (name + ".jsonl")) != result[name + "_sha256"]:
            raise ValueError("Raw outcome hash mismatch")
    predictions = read_jsonl(folder / "predictions.jsonl")
    generated = read_jsonl(folder / "generation.jsonl")
    audit_predictions(predictions, rows)
    if len(generated) != len(rows):
        raise ValueError("Incomplete generation")
    for g, r in zip(generated, rows, strict=True):
        if (any(g[k] != r[k] for k in ("id", "task", "answer"))
                or g["prediction"] != generation_label(g["response"], g["truncated"])
                or not 1 <= g["output_tokens"] <= 32 or (g["truncated"] and g["output_tokens"] != 32)
                or g["prompt_sha256"] != hashlib.sha256(prompt_for(r).encode()).hexdigest()):
            raise ValueError("Generation audit mismatch")
    if result["tasks"] != summarize(predictions, rows) or result["free_generation"] != generation_counts(generated):
        raise ValueError("Summary differs from raw outcomes")
    return result, predictions, generated


def compare(folder, expected, output):
    _, spec, rows = verify_panel(folder, expected)
    if (output / "comparison.json").exists():
        raise ValueError("Preserve existing comparison")
    arms = {a: read_arm(output / a, expected, a, m, rows) for a, m in spec["models"].items()}
    parent = arms["parent"][0]
    if any(r[0]["gpu"] != parent["gpu"] or r[0]["versions"] != parent["versions"] for r in arms.values()):
        raise ValueError("Final hardware/software mismatch")
    comparisons = {}
    contrasts = [("parent", "navi_v3"), ("parent", "foundation_sec_8b"), ("foundation_sec_8b", "navi_v3")]
    if "navi_v3_grpo" in arms:
        contrasts += [("parent", "navi_v3_grpo"), ("navi_v3", "navi_v3_grpo"), ("foundation_sec_8b", "navi_v3_grpo")]
    for left, right in contrasts:
        p = {task: paired([r for r in arms[left][1] if r["task"] == task],
                          [r for r in arms[right][1] if r["task"] == task]) for task in COUNTS}
        for task, value in p.items():
            value["scope"] = "exposed historical panel" if task.startswith("legacy_") else "locked confirmation; intervals unadjusted across contrasts"
        fresh = lambda a: {**arms[a][0], "free_generation": generation_counts([g for g in arms[a][2] if not g["task"].startswith("legacy_")])}
        comparisons[right + "_minus_" + left] = {"paired": p, "verdict": verdict(p, fresh(left), fresh(right))}
    write_json(output / "comparison.json", {"status": "audited", "plan_sha256": expected,
        "scores": {a: r[0]["tasks"] for a, r in arms.items()},
        "free_generation": {a: {t: generation_counts([g for g in r[2] if g["task"] == t]) for t in COUNTS} for a, r in arms.items()},
        "comparisons": comparisons, "final_test_opened": True,
        "primary_contrast": "navi_v3_grpo_minus_navi_v3" if "navi_v3_grpo" in arms else "navi_v3_minus_parent",
        "limitations": "Native chat versus base completion wrappers; public-benchmark pretraining contamination unknown; no retuning on these final outcomes"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    l = sub.add_parser("lock")
    for name in ("selection", "bundle", "baseline", "adapter", "output"):
        l.add_argument("--" + name, type=Path, required=True)
    for name in ("train-sha256", "baseline-sha256"):
        l.add_argument("--" + name, required=True)
    l.add_argument("--prior-files", type=Path, nargs=6, required=True)
    prep = sub.add_parser("prepare")
    for name in ("lock", "raw-cti", "legacy-cti", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--lock-sha256", required=True)
    for mode in ("score", "compare"):
        s = sub.add_parser(mode)
        s.add_argument("--frozen", type=Path, required=True)
        s.add_argument("--plan-sha256", required=True)
        s.add_argument("--output", type=Path, required=True)
        if mode == "score":
            s.add_argument("--arm", required=True)
    a = p.parse_args()
    if a.mode == "lock":
        lock(a.selection, a.bundle, a.train_sha256, a.baseline.resolve(), a.baseline_sha256, a.adapter, a.prior_files, a.output)
    elif a.mode == "prepare":
        prepare(a.lock, a.lock_sha256, a.raw_cti, a.legacy_cti, a.output)
    elif a.mode == "score":
        score(a.frozen, a.plan_sha256, a.arm, a.output)
    else:
        compare(a.frozen, a.plan_sha256, a.output)


if __name__ == "__main__":
    main()
