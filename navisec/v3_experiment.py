"""Bounded v3 pilots and independently audited transfer checkpoint selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from navisec.choice_panel import score_model, write_json
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions, validate_sft_splits, validate_training_rows
from navisec.v3_baseline import (TASKS, audit_predictions, generate_audit, generation_counts,
                                 generation_label, paired, summarize, verify_plan)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def baseline_inputs(root, expected):
    old = Path.cwd()
    try:
        os.chdir(root)
        return verify_plan(root / "frozen", expected)
    finally:
        os.chdir(old)


def training_inputs(bundle, expected):
    if sha256_file(bundle / "manifest.json") != expected:
        raise ValueError("Training manifest mismatch")
    spec = load(bundle / "manifest.json")
    if (spec["format"], spec["model"], spec["revision"]) != ("navi_v3_sft_v1", BASE_MODEL, BASE_REVISION):
        raise ValueError("Unknown training specification")
    parts = {}
    for split in ("train", "dev"):
        path = bundle / f"{split}.jsonl"
        if sha256_file(path) != spec[split]["sha256"]:
            raise ValueError("Frozen SFT file changed")
        parts[split] = read_jsonl(path)
        validate_training_rows(parts[split], spec[split]["n"])
    validate_sft_splits(parts["train"], parts["dev"])
    return spec


def score(baseline, expected, adapter, output, smoke=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    verify_payload(Path.cwd())
    plan, rows = baseline_inputs(baseline, expected)
    if output.exists():
        raise ValueError("Score output exists; preserve it and use a separately versioned run")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one assigned BF16 GPU")
    fingerprint = adapter_fingerprint(adapter) if adapter else None
    if adapter and not fingerprint:
        raise ValueError("Missing adapter")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter)).eval()
    if smoke:
        rows = rows[:4]
    predictions, audit = score_model(model, tokenizer, rows, qwen=True)
    generation_rows = rows[:2] if smoke else [r for r in rows if r["id"] in set(plan["generation_ids"])]
    generated = generate_audit(model, tokenizer, generation_rows, plan["generation_max_new_tokens"])
    audit_predictions(predictions, rows)
    if adapter and adapter_fingerprint(adapter) != fingerprint:
        raise ValueError("Adapter changed during evaluation")
    output.mkdir(parents=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "generation.jsonl", generated)
    summary = {"status": "completed", "scope": "smoke" if smoke else "development",
               "baseline_plan_sha256": expected, "questions_sha256": plan["questions_sha256"],
               "adapter": str(adapter.resolve()) if adapter else None, "adapter_sha256": fingerprint,
               "gpu": torch.cuda.get_device_name(0), "job_id": os.environ.get("JOB_ID"),
               "versions": environment_versions(), "tasks": summarize(predictions, rows),
               "free_generation": generation_counts(generated), **audit,
               "predictions_sha256": sha256_file(output / "predictions.jsonl"),
               "generation_sha256": sha256_file(output / "generation.jsonl"),
               "code_manifest_sha256": sha256_file(Path("payload_manifest.json"))}
    write_json(output / "summary.json", summary)
    print(json.dumps({"score": str(output), "tasks": {t: {k: v for k, v in r.items() if k != "subjects"}
                                                    for t, r in summary["tasks"].items()},
                      "generation": summary["free_generation"]}), flush=True)


def read_scores(folder, plan, rows):
    summary = load(folder / "summary.json")
    if summary["status"] != "completed" or summary["scope"] != "development":
        raise ValueError("Incomplete development score")
    if summary["questions_sha256"] != plan["questions_sha256"]:
        raise ValueError("Scoring question mismatch")
    for name in ("predictions", "generation"):
        if sha256_file(folder / f"{name}.jsonl") != summary[f"{name}_sha256"]:
            raise ValueError("Predictions were changed")
    predictions = read_jsonl(folder / "predictions.jsonl")
    audit_predictions(predictions, rows)
    if summarize(predictions, rows) != summary["tasks"]:
        raise ValueError("Summary disagrees with raw predictions")
    generated = read_jsonl(folder / "generation.jsonl")
    expected_ids = [r["id"] for r in rows if r["id"] in set(plan["generation_ids"])]
    if [r["id"] for r in generated] != expected_ids:
        raise ValueError("Generation IDs changed")
    labels = {r["id"]: r["answer"] for r in rows}
    for r in generated:
        if r["answer"] != labels[r["id"]] or r["prediction"] != generation_label(r["response"], r["truncated"]):
            raise ValueError("Raw generation failed reparse")
    if generation_counts(generated) != summary["free_generation"]:
        raise ValueError("Raw generation counts disagree")
    return summary, predictions


def promotion(parent, adapted):
    cyber, general = TASKS
    if parent["tasks"][cyber]["n"] != 200 or parent["tasks"][general]["n"] != 570:
        raise ValueError("Promotion requires the full development panel")
    delta = (adapted["tasks"][cyber]["correct"] - parent["tasks"][cyber]["correct"]) / 200
    general_delta = adapted["tasks"][general]["subject_macro"] - parent["tasks"][general]["subject_macro"]
    format_ok = all(adapted["free_generation"][k] <= parent["free_generation"][k] for k in ("invalid", "truncated"))
    return {"pass": delta >= .03 - 1e-9 and general_delta >= -1e-9 and format_ok,
            "cyber_delta_pp": delta * 100, "general_macro_delta_pp": general_delta * 100,
            "generation_nonregression": format_ok,
            "rule": "+3pp cyber, nonnegative MMLU macro, no more invalid/truncated; development screen only"}


def compare_run(baseline, expected, output):
    plan, rows = baseline_inputs(baseline, expected)
    parent, pp = read_scores(output / "scores/parent", plan, rows)
    candidates = {}
    for folder in sorted((output / "scores").glob("checkpoint-*")):
        result, predictions = read_scores(folder, plan, rows)
        if result["gpu"] != parent["gpu"] or result["baseline_plan_sha256"] != expected:
            raise ValueError("Mismatched parent/candidate protocol or hardware")
        if adapter_fingerprint(Path(result["adapter"])) != result["adapter_sha256"]:
            raise ValueError("Checkpoint fingerprint changed")
        if all(a["scores"] == b["scores"] for a, b in zip(pp, predictions, strict=True)):
            raise ValueError("Inactive adapter")
        candidates[folder.name] = {"adapter": result["adapter"], "adapter_sha256": result["adapter_sha256"],
            "promotion": promotion(parent, result),
            "paired": {t: paired([r for r in pp if r["task"] == t], [r for r in predictions if r["task"] == t]) for t in TASKS},
            "scores": result["tasks"], "free_generation": result["free_generation"]}
    expected_checkpoints = {p.name for p in (output / "sft").glob("checkpoint-*") if p.is_dir()}
    if not candidates or set(candidates) != expected_checkpoints:
        raise ValueError("Missing checkpoint transfer evaluation")
    eligible = [k for k, v in candidates.items() if v["promotion"]["pass"]]
    best = max(eligible, key=lambda k: (candidates[k]["promotion"]["cyber_delta_pp"],
               candidates[k]["promotion"]["general_macro_delta_pp"], -int(k.split("-")[-1]))) if eligible else None
    report = {"status": "audited", "baseline_plan_sha256": expected, "selected": best or "parent",
              "candidates": candidates, "parent": parent["tasks"], "final_test_opened": False,
              "interpretation": "Pilot development results only; a passing gate is not evidence of final superiority"}
    write_json(output / "comparison.json", report)
    print(json.dumps({"selected": report["selected"], "gates": {k: v["promotion"] for k, v in candidates.items()}}, indent=2), flush=True)


def launch(command):
    print("RUN " + " ".join(map(str, command)), flush=True)
    subprocess.run([str(x) for x in command], check=True)


def pilot(bundle, manifest_sha, baseline, expected, output, rate, seed):
    verify_payload(Path.cwd())
    spec = training_inputs(bundle, manifest_sha)
    baseline_inputs(baseline, expected)
    previous = load(baseline / "results/comparison.json")
    if previous["status"] != "audited" or previous["plan_sha256"] != expected:
        raise ValueError("Stage 0 must have finished successfully")
    if output.exists():
        raise ValueError("Pilot output already exists; preserve it and explicitly version a restart")
    if rate not in (5e-6, 1e-5):
        raise ValueError("Outside the bounded pilot learning-rate plan")
    output.mkdir(parents=True)
    write_json(output / "experiment.json", {"training_manifest_sha256": manifest_sha, "baseline_plan_sha256": expected,
               "learning_rate": rate, "seed": seed, "epochs": .5, "milestones": [.1, .25, .5],
               "code_manifest_sha256": sha256_file(Path("payload_manifest.json")), "job_id": os.environ.get("JOB_ID")})
    base = [sys.executable, "-m", "navisec.train_sft", "--train", bundle / "train.jsonl",
            "--expected-count", spec["train"]["n"], "--max-length", 2048, "--loss-mode", "final-response-v1",
            "--learning-rate", rate, "--lora-rank", 16, "--gradient-accumulation", 16,
            "--seed", seed, "--save-total-limit", 0, "--checkpoint-selection", "external"]
    scorer = [sys.executable, "-m", "navisec.v3_experiment", "score", "--baseline", baseline, "--baseline-sha256", expected]
    launch(base + ["--max-steps", 2, "--output", output / "smoke"])
    launch(scorer + ["--adapter", output / "smoke/final_adapter", "--output", output / "smoke_reload", "--smoke"])
    smoke = load(output / "smoke/run_manifest.json")
    if smoke["status"] != "completed" or not smoke["nonzero_lora_b_parameters"]:
        raise ValueError("Smoke training did not update the adapter")
    launch(scorer + ["--output", output / "scores/parent"])
    launch(base + ["--dev", bundle / "dev.jsonl", "--epochs", .5, "--checkpoint-fractions", "0.1,0.25,0.5", "--output", output / "sft"])
    if load(output / "sft/run_manifest.json")["status"] != "completed":
        raise ValueError("Pilot did not complete")
    checkpoints = sorted((output / "sft").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not 2 <= len(checkpoints) <= 4:
        raise ValueError(f"Unexpected pilot checkpoint count: {len(checkpoints)}")
    for path in checkpoints:
        launch(scorer + ["--adapter", path, "--output", output / "scores" / path.name])
    compare_run(baseline, expected, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("score", "pilot", "compare"))
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--baseline-sha256", required=True)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.mode == "score":
        score(a.baseline.resolve(), a.baseline_sha256, a.adapter, a.output, a.smoke)
    elif a.mode == "pilot":
        pilot(a.bundle, a.manifest_sha256, a.baseline.resolve(), a.baseline_sha256, a.output, a.learning_rate, a.seed)
    else:
        compare_run(a.baseline.resolve(), a.baseline_sha256, a.output)


if __name__ == "__main__":
    main()
