"""Lock a development winner before constructing and scoring untouched tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from navisec.choice_panel import prompt_for, score_model, write_json
from navisec.choice_panel_data import read_cti
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.knowledge_pilot import document
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.v3_baseline import (
    MMLU_REPO, MMLU_REVISION, SEED, audit_predictions, checked, exposed_ids,
    generate_audit, generation_counts, generation_label, paired, select_mmlu, summarize,
)
from navisec.v3_experiment import baseline_inputs, load, promotion, read_scores, training_inputs
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions

TASKS = ("defensive_cti_mcq", "mmlu_confirmation")
PROTOCOL = "v3-confirmation: BF16, native no-thinking, zero-shot bare A/B/C/D logits"
RULE = "positive cyber gain with paired 95% lower bound > 0; observed MMLU macro and format nonregression"


def lock_winner(run, baseline, expected, sft, prior_train_files, output):
    verify_payload(Path.cwd())
    if output.exists():
        raise ValueError("Winner already locked; do not select after final outcomes")
    plan, rows = baseline_inputs(baseline, expected)
    experiment = load(run / "experiment.json")
    training_inputs(sft, experiment["training_manifest_sha256"])
    previous_hashes = load(baseline / "bundle/seed_manifest.json")["prior_sft_sha256"]
    if sorted(sha256_file(p) for p in prior_train_files) != sorted(previous_hashes):
        raise ValueError("Must screen all four prior SFT train/dev files")
    train_files = [*prior_train_files, sft / "train.jsonl", sft / "dev.jsonl"]
    report = load(run / "comparison.json")
    selected = report["selected"]
    if report["status"] != "audited" or report["baseline_plan_sha256"] != expected or selected == "parent":
        raise ValueError("No passing development winner")
    if selected not in report["candidates"] or Path(selected).name != selected:
        raise ValueError("Invalid selected checkpoint")
    parent, pp = read_scores(run / "scores/parent", plan, rows)
    result, cp = read_scores(run / "scores" / selected, plan, rows)
    gate = promotion(parent, result)
    adapter = Path(result["adapter"])
    if (not gate["pass"] or parent["gpu"] != result["gpu"]
            or parent["versions"] != result["versions"]
            or parent["baseline_plan_sha256"] != expected
            or result["baseline_plan_sha256"] != expected
            or adapter_fingerprint(adapter) != result["adapter_sha256"]
            or all(a["scores"] == b["scores"] for a, b in zip(pp, cp, strict=True))):
        raise ValueError("Selected checkpoint failed independent lock audit")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "format": "navi_v3_winner_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "adapter": str(adapter.resolve()), "adapter_sha256": result["adapter_sha256"],
        "baseline_root": str(baseline.resolve()), "baseline_plan_sha256": expected,
        "development_run": str(run.resolve()), "development_report_sha256": sha256_file(run / "comparison.json"),
        "development_score_sha256": sha256_file(run / "scores" / selected / "summary.json"),
        "training_inputs": {str(p.resolve()): sha256_file(p) for p in train_files},
        "training_manifest_sha256": experiment["training_manifest_sha256"],
        "model": BASE_MODEL, "revision": BASE_REVISION, "protocol": PROTOCOL,
        "confirmation_rule": RULE, "mmlu_per_subject": 20, "cti_n": 200,
        "generation": "all final questions; exact A/B/C/D; 32-token limit; invalid/truncated wrong",
        "final_outcomes_opened": False, "development_gate": gate,
        "code_manifest_sha256": sha256_file(Path("payload_manifest.json")),
    })
    print(json.dumps({"winner_lock_sha256": sha256_file(output), "adapter": str(adapter)}), flush=True)


def verify_lock(path, expected):
    verify_payload(Path.cwd())
    if sha256_file(path) != expected:
        raise ValueError("Winner lock fingerprint mismatch")
    spec = load(path)
    if (spec["format"] != "navi_v3_winner_v1" or spec["protocol"] != PROTOCOL
            or spec["confirmation_rule"] != RULE or spec["model"] != BASE_MODEL
            or spec["revision"] != BASE_REVISION or spec["final_outcomes_opened"]
            or spec["code_manifest_sha256"] != sha256_file(Path("payload_manifest.json"))
            or adapter_fingerprint(Path(spec["adapter"])) != spec["adapter_sha256"]):
        raise ValueError("Locked model or protocol changed")
    if len(spec["training_inputs"]) != 6 or any(sha256_file(Path(p)) != h for p, h in spec["training_inputs"].items()):
        raise ValueError("Locked training inputs changed")
    return spec


def select_confirmation_cti(raw, ids_spec, development, train_files):
    if sha256_file(raw) != ids_spec["raw_cti_sha256"] or ids_spec["seed"] != SEED:
        raise ValueError("Reserved CTI source changed")
    ids = ids_spec["ids"]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Expected exactly 200 reserved CTI IDs")
    by_id = {r["id"]: r for r in read_cti(raw)}
    selected = checked([by_id[i] for i in ids])
    documents = {document(r["source_url"]) for r in selected}
    if (documents != set(ids_spec["source_documents"])
            or documents & {document(r["source_url"]) for r in development if r["task"] == TASKS[0]}):
        raise ValueError("Final CTI source groups changed or overlap development")
    if set(ids) & {r["id"] for r in development} or exposed_ids(selected, train_files):
        raise ValueError("Reserved final questions overlap development or accepted training")
    return selected


def prepare(lock, expected, raw_cti, output):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    spec = verify_lock(lock, expected)
    train_files = [Path(p) for p in spec["training_inputs"]]
    if output.exists():
        raise ValueError("Final set already frozen; do not resample")
    baseline = Path(spec["baseline_root"])
    _, development = baseline_inputs(baseline, spec["baseline_plan_sha256"])
    ids_spec = load(baseline / "bundle/confirmation_ids.json")
    cti = select_confirmation_cti(raw_cti, ids_spec, development, train_files)
    info = HfApi().dataset_info(MMLU_REPO, revision=MMLU_REVISION)
    if info.sha != MMLU_REVISION:
        raise ValueError("MMLU revision changed")
    files = sorted(s.rfilename for s in info.siblings
                   if s.rfilename.startswith("all/test-") and s.rfilename.endswith(".parquet"))
    if not files:
        raise ValueError("Missing pinned MMLU test split")
    raw, source_files = [], {}
    for name in files:
        path = Path(hf_hub_download(MMLU_REPO, name, repo_type="dataset", revision=MMLU_REVISION))
        raw.extend({**r, "source_split": "test"} for r in pq.read_table(path).to_pylist())
        source_files[name] = sha256_file(path)
    protected = load(baseline / "bundle/tiny_stems.json")["stems"] + [r["question_text"] for r in development]
    general, audit = select_mmlu(raw, protected, train_files, per_subject=20)
    if audit["subjects"] != 57:
        raise ValueError("Expected all 57 MMLU subjects")
    for row in general:
        row["task"] = TASKS[1]
        row["id"] = row["id"].replace("mmlu_development:", "mmlu_confirmation:", 1)
    rows = checked(cti + general)
    output.mkdir(parents=True)
    write_jsonl(output / "questions.jsonl", rows)
    write_json(output / "plan.json", {
        "format": "navi_v3_confirmation_v1", "protocol": PROTOCOL, "winner_lock_sha256": expected,
        "winner_lock": str(lock.resolve()), "questions_sha256": sha256_file(output / "questions.jsonl"),
        "task_counts": dict(Counter(r["task"] for r in rows)), "generation_max_new_tokens": 32,
        "generation_ids": [r["id"] for r in rows], "model": BASE_MODEL, "revision": BASE_REVISION,
        "confirmation_ids_sha256": sha256_file(baseline / "bundle/confirmation_ids.json"),
        "training_inputs": {str(p.resolve()): sha256_file(p) for p in train_files},
        "mmlu": {"revision": MMLU_REVISION, "files": source_files, **audit},
        "created_utc": datetime.now(timezone.utc).isoformat(), "model_outcomes_seen": False,
        "limitation": "Lexical screening cannot establish semantic or pretraining independence",
    })
    print(json.dumps({"confirmation_plan_sha256": sha256_file(output / "plan.json"), "counts": dict(Counter(r["task"] for r in rows))}), flush=True)


def verify_final(frozen, expected):
    if sha256_file(frozen / "plan.json") != expected:
        raise ValueError("Final plan fingerprint mismatch")
    plan = load(frozen / "plan.json")
    spec = verify_lock(Path(plan["winner_lock"]), plan["winner_lock_sha256"])
    if (plan["format"] != "navi_v3_confirmation_v1" or plan["protocol"] != PROTOCOL
            or plan["questions_sha256"] != sha256_file(frozen / "questions.jsonl")
            or plan["model_outcomes_seen"]):
        raise ValueError("Final data or protocol changed")
    rows = checked(read_jsonl(frozen / "questions.jsonl"))
    if Counter(r["task"] for r in rows) != Counter({TASKS[0]: 200, TASKS[1]: 1140}):
        raise ValueError("Incomplete final panel")
    if plan["generation_ids"] != [r["id"] for r in rows] or plan["generation_max_new_tokens"] != 32:
        raise ValueError("Final generation protocol changed")
    return plan, spec, rows


def score(frozen, expected, arm, output):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    plan, spec, rows = verify_final(frozen, expected)
    if output.exists():
        raise ValueError("Final result already exists; preserve all outcomes")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one assigned BF16 GPU")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    if arm == "candidate":
        model = PeftModel.from_pretrained(model, spec["adapter"]).eval()
    predictions, audit = score_model(model, tokenizer, rows, qwen=True)
    generated = generate_audit(model, tokenizer, rows, plan["generation_max_new_tokens"])
    verify_final(frozen, expected)
    output.mkdir(parents=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "generation.jsonl", generated)
    write_json(output / "summary.json", {
        "status": "completed", "scope": "confirmation", "arm": arm, "plan_sha256": expected,
        "adapter_sha256": spec["adapter_sha256"] if arm == "candidate" else None,
        "gpu": torch.cuda.get_device_name(0), "job_id": os.environ.get("JOB_ID"),
        "versions": environment_versions(), "tasks": summarize(predictions, rows),
        "free_generation": generation_counts(generated), **audit,
        "predictions_sha256": sha256_file(output / "predictions.jsonl"),
        "generation_sha256": sha256_file(output / "generation.jsonl"),
    })
    print(json.dumps({"arm": arm, "status": "completed", "n": len(rows)}), flush=True)


def read_final(folder, plan_sha, spec, rows, arm):
    result = load(folder / "summary.json")
    if (result["status"] != "completed" or result["scope"] != "confirmation"
            or result["arm"] != arm or result["plan_sha256"] != plan_sha
            or result["adapter_sha256"] != (spec["adapter_sha256"] if arm == "candidate" else None)):
        raise ValueError("Wrong or incomplete final arm")
    for name in ("predictions", "generation"):
        if sha256_file(folder / f"{name}.jsonl") != result[f"{name}_sha256"]:
            raise ValueError("Final raw outputs changed")
    predictions = read_jsonl(folder / "predictions.jsonl")
    audit_predictions(predictions, rows)
    generated = read_jsonl(folder / "generation.jsonl")
    if len(generated) != len(rows):
        raise ValueError("Incomplete final generation")
    for p, r in zip(generated, rows, strict=True):
        if (any(p[k] != r[k] for k in ("id", "task", "answer"))
                or p["prediction"] != generation_label(p["response"], p["truncated"])
                or not 1 <= p["output_tokens"] <= 32 or (p["truncated"] and p["output_tokens"] != 32)
                or p["prompt_sha256"] != hashlib.sha256(prompt_for(r).encode()).hexdigest()):
            raise ValueError("Final generation audit failed")
    if summarize(predictions, rows) != result["tasks"] or generation_counts(generated) != result["free_generation"]:
        raise ValueError("Final summary disagrees with raw outputs")
    return result, predictions, generated


def verdict(comparisons, parent, candidate):
    cyber = comparisons[TASKS[0]]
    general_delta = candidate["tasks"][TASKS[1]]["subject_macro"] - parent["tasks"][TASKS[1]]["subject_macro"]
    format_ok = all(candidate["free_generation"][k] <= parent["free_generation"][k] for k in ("invalid", "truncated"))
    observed = cyber["delta_percentage_points"] > 0 and general_delta >= 0 and format_ok
    supported = observed and cyber["paired_bootstrap_95_percent_interval_pp"][0] > 0
    return {"supported_cyber_specialization": supported, "observed_gain_only": observed and not supported,
            "general_macro_delta_pp": general_delta * 100, "observed_format_nonregression": format_ok,
            "rule": RULE, "scope": "These tests assess defensive MCQ performance, not comprehensive cybersecurity capability",
            "general_retention_caveat": "Nonnegative observed macro accuracy is not statistical proof of noninferiority"}


def compare(frozen, expected, output):
    _, spec, rows = verify_final(frozen, expected)
    if (output / "comparison.json").exists():
        raise ValueError("Final comparison already recorded")
    parent, pp, pg = read_final(output / "parent", expected, spec, rows, "parent")
    candidate, cp, cg = read_final(output / "candidate", expected, spec, rows, "candidate")
    if parent["gpu"] != candidate["gpu"] or parent["versions"] != candidate["versions"]:
        raise ValueError("Final arms used different hardware or software")
    if all(a["scores"] == b["scores"] for a, b in zip(pp, cp, strict=True)):
        raise ValueError("Final adapter appears inactive")
    comparisons, generation = {}, {}
    for task in TASKS:
        comparisons[task] = paired([r for r in pp if r["task"] == task], [r for r in cp if r["task"] == task])
        generation[task] = paired([r for r in pg if r["task"] == task], [r for r in cg if r["task"] == task])
        comparisons[task]["scope"] = generation[task]["scope"] = "locked single-candidate confirmation"
    result = {"status": "audited", "plan_sha256": expected, "scores": {"parent": parent["tasks"], "candidate": candidate["tasks"]},
              "paired": comparisons, "free_generation_paired": generation, "verdict": verdict(comparisons, parent, candidate),
              "final_test_opened": True, "restriction": "No further selection or training may treat these questions as untouched"}
    write_json(output / "comparison.json", result)
    print(json.dumps(result["verdict"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    lock = sub.add_parser("lock")
    lock.add_argument("--run", type=Path, required=True)
    lock.add_argument("--baseline", type=Path, required=True)
    lock.add_argument("--baseline-sha256", required=True)
    lock.add_argument("--sft", type=Path, required=True)
    lock.add_argument("--prior-train-files", type=Path, nargs=4, required=True)
    lock.add_argument("--output", type=Path, required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--lock", type=Path, required=True)
    prep.add_argument("--lock-sha256", required=True)
    prep.add_argument("--raw-cti", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    for mode in ("score", "compare"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--frozen", type=Path, required=True)
        cmd.add_argument("--plan-sha256", required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if mode == "score":
            cmd.add_argument("--arm", choices=("parent", "candidate"), required=True)
    a = p.parse_args()
    if a.mode == "lock":
        lock_winner(a.run, a.baseline.resolve(), a.baseline_sha256, a.sft, a.prior_train_files, a.output)
    elif a.mode == "prepare":
        prepare(a.lock, a.lock_sha256, a.raw_cti, a.output)
    elif a.mode == "score":
        score(a.frozen, a.plan_sha256, a.arm, a.output)
    else:
        compare(a.frozen, a.plan_sha256, a.output)


if __name__ == "__main__":
    main()
