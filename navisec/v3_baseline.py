"""Freeze and audit Navi v3 development baselines without opening final answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from zipfile import ZIP_DEFLATED, ZipFile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from navisec.choice_panel import classify, prompt_for, score_model, write_json
from navisec.choice_panel_data import defensive_candidate, read_cti, word_key
from navisec.evaluate import adapter_fingerprint, completed_tokens
from navisec.generate_verified import write_jsonl
from navisec.knowledge_pilot import document
from navisec.package_scc import verify_payload
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions

SEED = "navi-v3-transfer-20261208-v1"
MMLU_REPO = "cais/mmlu"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
TASKS = ("defensive_cti_mcq", "mmlu_development")
PROTOCOL = "v3-development: BF16, no-thinking, zero-shot bare A/B/C/D logits; free generation separately"
CTI_COUNT = 200
PER_SUBJECT = 10


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rank(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def literal_key(text):
    return " ".join(text.casefold().split())


def checked(rows, choice_key=word_key):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty questions or duplicate IDs")
    for r in rows:
        if (not r["question_text"].strip() or r["answer"] not in "ABCD"
                or len(r["answer"]) != 1 or len(r["choices"]) != 4
                or len({choice_key(c) for c in r["choices"]}) != 4
                or any(not c.strip() for c in r["choices"])):
            raise ValueError(f"Malformed question: {r['id']}")
    return rows


def prior_data(data):
    return [data / name for name in (
        "redsage/repair_v1/train.jsonl", "redsage/repair_v1/dev.jsonl",
        "knowledge_full/full_v1/train.jsonl", "knowledge_full/full_v1/dev.jsonl",
    )]


def exposed_ids(candidates, files):
    index = OverlapIndex(candidates, threshold=0.45)
    exposed = set()
    for path in files:
        for row in read_jsonl(path):
            for message in row["messages"]:
                exposed.update(index.matches(message["content"]))
    return exposed


def pick_cti(candidates, prior, train_files, n=CTI_COUNT):
    """Outcome-blind source-group partition; no prediction enters this function."""
    old = OverlapIndex(prior, threshold=0.45)
    pool = [r for r in candidates if not old.matches(r["question_text"])]
    exposed = exposed_ids(pool, train_files)
    pool = [r for r in pool if r["id"] not in exposed]
    selections = {}
    for split, parity in (("development", 0), ("confirmation", 1)):
        selected = []
        for row in sorted(pool, key=lambda r: rank(r["id"])):
            if int(rank("document:" + document(row["source_url"])), 16) % 2 != parity:
                continue
            earlier = selections.get("development", []) + selected
            if earlier and OverlapIndex(earlier, threshold=0.45).matches(row["question_text"]):
                continue
            selected.append(row)
            if len(selected) == n:
                break
        if len(selected) != n:
            raise ValueError(f"Unfilled CTI {split} quota: {len(selected)}/{n}")
        selections[split] = checked(selected)
    return selections, {"raw_candidates": len(candidates), "eligible": len(pool),
                        "prior_sft_overlap": len(exposed)}


def prepare_seed(root, output):
    import pyarrow.parquet as pq

    if output.exists():
        raise ValueError("Seed output already exists; refusing to overwrite")
    data = root / "data"
    old_manifest = data / "eval/redsage_v1/manifest.json"
    reserved = load(old_manifest)
    prior_paths = [data / "eval" / name for name in (
        "midway_public.jsonl", "phase1_diagnostics.jsonl", "phase1_quick_diagnostics.jsonl",
        "redsage_v1/development.jsonl", "choice_panel_v1/cti.jsonl",
    )]
    prior = [r for p in prior_paths for r in read_jsonl(p) if r.get("question_text")]
    excluded = set(reserved["splits"]["final"]["ids"]) | {r["id"] for r in prior}
    raw_path = data / "eval_raw/cti-mcq.tsv"
    # The old final JSONL is deliberately never opened. Raw public pool is used
    # for ID-based selection only; no answers or outcomes affect membership.
    pool = [r for r in read_cti(raw_path) if r["id"] not in excluded and defensive_candidate(r)]
    sft_paths = prior_data(data)
    selected, audit = pick_cti(pool, prior, sft_paths)
    tiny = root / "tmp/knowledge_pilot_tinymmlu_audit_only.parquet"
    tiny_stems = pq.read_table(tiny, columns=["question"]).column("question").to_pylist()
    output.mkdir(parents=True)
    write_jsonl(output / "cti_development.jsonl", selected["development"])
    write_json(output / "confirmation_ids.json", {
        "ids": [r["id"] for r in selected["confirmation"]],
        "source_documents": sorted({document(r["source_url"]) for r in selected["confirmation"]}),
        "raw_cti_sha256": sha256_file(raw_path), "seed": SEED,
        "restriction": "IDs only. Final questions/answers are absent from this payload.",
    })
    write_json(output / "tiny_stems.json", {"stems": tiny_stems})
    files = {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "seed_manifest.json", {
        "format": "navi_v3_seed_v1", "seed": SEED, "files": files, "audit": audit,
        "cti_development": CTI_COUNT, "confirmation_ids_reserved": CTI_COUNT,
        "source_group_disjoint": True, "prior_final_file_opened": False,
        "prior_sft_sha256": [sha256_file(p) for p in sft_paths],
        "input_sha256": {str(p.relative_to(root)): sha256_file(p)
                         for p in [raw_path, old_manifest, tiny, *prior_paths, *sft_paths]},
        "limitations": "Lexical checks do not establish semantic or pretraining independence.",
    })
    print(json.dumps({"seed_sha256": sha256_file(output / "seed_manifest.json"), "audit": audit}))


def package(root, seed, output):
    if output.exists():
        raise ValueError("Archive already exists")
    files = {p.relative_to(root).as_posix(): p for folder, pattern in (("navisec", "*.py"), ("tests", "test_*.py"))
             for p in (root / folder).glob(pattern)}
    for name in ("pyproject.toml", "NAVI_V3_PLAN.md", "scripts/scc_v3_baseline.sh", "scripts/scc_v3_prepare.sh"):
        files[name] = root / name
    for name in ("seed_manifest.json", "cti_development.jsonl", "confirmation_ids.json", "tiny_stems.json"):
        files["bundle/" + name] = seed / name
    manifest = {"format": "navi_scc_payload_v1", "files": {n: sha256_file(p) for n, p in sorted(files.items())}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("payload_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"path": str(output), "sha256": sha256_file(output), "files": len(files), "bytes": output.stat().st_size}))


def verify_seed(bundle, expected):
    if sha256_file(bundle / "seed_manifest.json") != expected:
        raise ValueError("Seed manifest fingerprint mismatch")
    spec = load(bundle / "seed_manifest.json")
    if spec["format"] != "navi_v3_seed_v1" or spec["seed"] != SEED:
        raise ValueError("Unknown seed format")
    for name, digest in spec["files"].items():
        if Path(name).name != name or sha256_file(bundle / name) != digest:
            raise ValueError(f"Seed file fingerprint mismatch: {name}")
    return spec


def select_mmlu(raw_rows, tiny_stems, train_files, per_subject=PER_SUBJECT, exclude_conflicts=False,
                preserve_symbols=False):
    protected = OverlapIndex([{"id": str(i), "question_text": s} for i, s in enumerate(tiny_stems)], 0.45)
    unique = {}
    rejected = Counter()
    item_key = literal_key if preserve_symbols else word_key
    conflicts = set()
    if exclude_conflicts:
        # Discard every occurrence of ambiguous items, including cross-subject copies.
        labels = defaultdict(set)
        for row in raw_rows:
            if isinstance(row["answer"], int) and 0 <= row["answer"] <= 3:
                key = (item_key(row["question"]), tuple(item_key(c) for c in row["choices"]))
                labels[key].add(row["answer"])
        conflicts = {key for key, answers in labels.items() if len(answers) > 1}
        rejected["conflicting_full_items"] = len(conflicts)
    for i, r in enumerate(raw_rows):
        identity = json.dumps([r["subject"], item_key(r["question"]), [item_key(c) for c in r["choices"]]])
        if not isinstance(r["answer"], int) or not 0 <= r["answer"] <= 3:
            rejected["invalid_label"] += 1
            continue
        if (item_key(r["question"]), tuple(item_key(c) for c in r["choices"])) in conflicts:
            rejected["conflicting_label_rows"] += 1
            continue
        item = {"id": "mmlu_development:" + rank(identity)[:24],
                "question_text": r["question"].strip(), "choices": [c.strip() for c in r["choices"]],
                "answer": "ABCD"[r["answer"]], "subject": r["subject"],
                "task": "mmlu_development", "source_row": i, "source_split": r.get("source_split", "unspecified")}
        try:
            checked([item], choice_key=item_key)
        except ValueError:
            rejected["malformed_source_item"] += 1
            continue
        if identity in unique:
            if unique[identity]["answer"] != item["answer"]:
                raise ValueError("Conflicting MMLU labels for an identical full item")
            rejected["duplicate_full_item"] += 1
            continue
        unique[identity] = item
    candidates = list(unique.values())
    checked(candidates, choice_key=item_key)
    exposed = exposed_ids(candidates, train_files)
    groups = defaultdict(list)
    seen = set()
    for row in sorted(candidates, key=lambda r: rank(r["id"])):
        identity = (item_key(row["question_text"]), tuple(item_key(c) for c in row["choices"]))
        if row["id"] in exposed or identity in seen or protected.matches(row["question_text"]):
            continue
        seen.add(identity)
        groups[row["subject"]].append(row)
    subjects = {r["subject"] for r in raw_rows}
    if any(len(groups[s]) < per_subject for s in subjects):
        raise ValueError("Unfilled MMLU subject quota after overlap screening: " +
                         str({s: len(groups[s]) for s in sorted(subjects) if len(groups[s]) < per_subject}))
    selected = [r for s in sorted(subjects) for r in groups[s][:per_subject]]
    return selected, {"subjects": len(subjects), "per_subject": per_subject,
                      "preserve_symbols": preserve_symbols,
                      "source_rows": len(raw_rows), "prior_sft_overlap": len(exposed),
                      "rejected": dict(rejected), "selected_source_splits": dict(Counter(r["source_split"] for r in selected))}


def prepare_remote(bundle, output, expected_seed, repair, knowledge):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    verify_payload(Path.cwd())
    spec = verify_seed(bundle, expected_seed)
    if output.exists():
        raise ValueError("Frozen output already exists")
    sft_files = [repair / "data/redsage/repair_v1/train.jsonl", repair / "data/redsage/repair_v1/dev.jsonl",
                 knowledge / "bundle/train.jsonl", knowledge / "bundle/dev.jsonl"]
    if [sha256_file(p) for p in sft_files] != spec["prior_sft_sha256"]:
        raise ValueError("Remote prior training data differ from the screened local files")
    info = HfApi().dataset_info(MMLU_REPO, revision=MMLU_REVISION)
    revision = info.sha
    if not re.fullmatch(r"[a-f0-9]{40}", revision or "") or revision != MMLU_REVISION:
        raise ValueError("Could not pin MMLU revision")
    files = sorted(x.rfilename for x in info.siblings
                   if x.rfilename.startswith(("all/validation-", "all/dev-")) and x.rfilename.endswith(".parquet"))
    if not any(n.startswith("all/dev-") for n in files) or not any(n.startswith("all/validation-") for n in files):
        raise ValueError("Missing canonical dev/validation parquet files; do not use the test split")
    raw = []
    source_files = {}
    for name in files:
        path = Path(hf_hub_download(MMLU_REPO, name, repo_type="dataset", revision=revision))
        split = "dev" if name.startswith("all/dev-") else "validation"
        raw.extend({**r, "source_split": split} for r in pq.read_table(path).to_pylist())
        source_files[name] = sha256_file(path)
    general, general_audit = select_mmlu(raw, load(bundle / "tiny_stems.json")["stems"], sft_files)
    if general_audit["subjects"] != 57:
        raise ValueError("Expected all 57 MMLU subjects")
    rows = checked(read_jsonl(bundle / "cti_development.jsonl") + general)
    adapters = {"v1": repair / "runs/redsage_repair_v1/sft/final_adapter",
                "v2": knowledge / "run/sft/final_adapter"}
    models = {"parent": {"adapter": None, "adapter_sha256": None}}
    for name, path in adapters.items():
        fingerprint = adapter_fingerprint(path)
        if not fingerprint:
            raise ValueError(f"Missing adapter: {name}")
        models[name] = {"adapter": str(path.resolve()), "adapter_sha256": fingerprint}
    generation_ids = [r["id"] for task in TASKS
                      for r in sorted((r for r in rows if r["task"] == task), key=lambda r: rank("generation:" + r["id"]))[:12]]
    output.mkdir(parents=True)
    write_jsonl(output / "questions.jsonl", rows)
    plan = {"format": "navi_v3_development_v1", "seed": SEED, "protocol": PROTOCOL,
            "created_utc": datetime.now(timezone.utc).isoformat(), "model": BASE_MODEL,
            "revision": BASE_REVISION, "seed_sha256": expected_seed, "models": models,
            "questions_sha256": sha256_file(output / "questions.jsonl"),
            "task_counts": dict(Counter(r["task"] for r in rows)),
            "mmlu": {"repo": MMLU_REPO, "revision": revision, "files": source_files, **general_audit},
            "generation_ids": generation_ids, "generation_max_new_tokens": 32,
            "generation_scoring": "exact A/B/C/D after stripping surrounding whitespace; invalid/truncated wrong",
            "payload_manifest_sha256": sha256_file(Path("payload_manifest.json")),
            "scope": "development only; no final outcomes; not checkpoint selection or training"}
    write_json(output / "plan.json", plan)
    print(json.dumps({"plan_sha256": sha256_file(output / "plan.json"),
                      "task_counts": plan["task_counts"], "mmlu_audit": general_audit}, indent=2))


def verify_plan(frozen, expected):
    verify_payload(Path.cwd())
    if sha256_file(frozen / "plan.json") != expected:
        raise ValueError("Development plan fingerprint mismatch")
    plan = load(frozen / "plan.json")
    if (plan["format"] != "navi_v3_development_v1" or plan["protocol"] != PROTOCOL
            or plan["model"] != BASE_MODEL or plan["revision"] != BASE_REVISION
            or plan["payload_manifest_sha256"] != sha256_file(Path("payload_manifest.json"))
            or plan["questions_sha256"] != sha256_file(frozen / "questions.jsonl")):
        raise ValueError("Frozen code, model or questions changed")
    rows = checked(read_jsonl(frozen / "questions.jsonl"))
    if dict(Counter(r["task"] for r in rows)) != plan["task_counts"]:
        raise ValueError("Frozen task counts changed")
    return plan, rows


def generation_label(text, truncated):
    value = text.strip()
    return value if not truncated and re.fullmatch(r"[ABCD]", value) else None


def generation_counts(generated):
    return {"n": len(generated),
            "correct": sum(p["prediction"] == p["answer"] for p in generated),
            "invalid": sum(p["prediction"] is None for p in generated),
            "truncated": sum(p["truncated"] for p in generated)}


def generate_audit(model, tokenizer, rows, max_tokens):
    import torch

    result = []
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos if eos is not None else tokenizer.eos_token_id]
    for row in rows:
        inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt_for(row)}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False,
                    return_dict=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens,
                                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
        ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
        ids, truncated = completed_tokens(ids, eos, max_tokens)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        result.append({"id": row["id"], "task": row["task"], "answer": row["answer"],
                       "response": text, "prediction": generation_label(text, truncated),
                       "truncated": truncated, "output_tokens": len(ids),
                       "prompt_sha256": hashlib.sha256(prompt_for(row).encode()).hexdigest()})
    return result


def summarize(predictions, rows):
    summary = {}
    by_id = {r["id"]: r for r in rows}
    for task in sorted({r["task"] for r in rows}):
        subset = [p for p in predictions if p["task"] == task]
        subjects = defaultdict(list)
        for p in subset:
            subjects[by_id[p["id"]].get("subject", "all")].append(p["prediction"] == p["answer"])
        counts = {s: {"n": len(v), "correct": sum(v)} for s, v in subjects.items()}
        summary[task] = {"n": len(subset), "correct": sum(p["prediction"] == p["answer"] for p in subset),
                         "accuracy": sum(p["prediction"] == p["answer"] for p in subset) / len(subset),
                         "subject_macro": sum(sum(v) / len(v) for v in subjects.values()) / len(subjects),
                         "subjects": counts}
    return summary


def run_arm(frozen, output, arm, expected):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    plan, rows = verify_plan(frozen, expected)
    if output.exists():
        raise ValueError("Model output already exists; use a separately versioned rerun")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected exactly one assigned BF16-capable GPU")
    spec = plan["models"][arm]
    if spec["adapter"] and adapter_fingerprint(Path(spec["adapter"])) != spec["adapter_sha256"]:
        raise ValueError("Adapter fingerprint mismatch")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
                       dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    if spec["adapter"]:
        model = PeftModel.from_pretrained(model, spec["adapter"]).eval()
    predictions, smoke = score_model(model, tokenizer, rows, qwen=True)
    generation_rows = [r for r in rows if r["id"] in set(plan["generation_ids"])]
    generated = generate_audit(model, tokenizer, generation_rows, plan["generation_max_new_tokens"])
    output.mkdir(parents=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "generation.jsonl", generated)
    summary = {"status": "completed", "arm": arm, "plan_sha256": expected, **spec,
               "gpu": torch.cuda.get_device_name(0), "job_id": os.environ.get("JOB_ID"),
               "versions": environment_versions(), "protocol": PROTOCOL, **smoke,
               "predictions_sha256": sha256_file(output / "predictions.jsonl"),
               "generation_sha256": sha256_file(output / "generation.jsonl"),
               "tasks": summarize(predictions, rows),
               "free_generation": generation_counts(generated)}
    write_json(output / "summary.json", summary)
    print(json.dumps({"arm": arm, "tasks": {t: {k: v for k, v in x.items() if k != "subjects"}
                                            for t, x in summary["tasks"].items()},
                      "free_generation": summary["free_generation"]}, indent=2))


def paired(parent, adapted):
    import numpy as np

    if len(parent) != len(adapted) or not parent:
        raise ValueError("Paired predictions must have matching nonempty rows")
    counts = Counter()
    for a, b in zip(parent, adapted, strict=True):
        if any(a[k] != b[k] for k in ("id", "task", "answer", "prompt_sha256")):
            raise ValueError("Mismatched paired items")
        counts[a["prediction"] == a["answer"], b["prediction"] == b["answer"]] += 1
    lost, gained = counts[True, False], counts[False, True]
    n, discordant = len(parent), lost + gained
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(lost, gained) + 1)) / 2**discordant)
    samples = np.random.default_rng(20261208).multinomial(n, [lost / n, gained / n, (n - discordant) / n], size=10000)
    ci = np.quantile((samples[:, 1] - samples[:, 0]) / n * 100, [.025, .975]).tolist()
    return {"n": n, "parent_only_correct": lost, "adapter_only_correct": gained,
            "both_correct": counts[True, True], "neither_correct": counts[False, False],
            "delta_percentage_points": (gained - lost) / n * 100,
            "paired_bootstrap_95_percent_interval_pp": ci, "exact_mcnemar_p": p,
            "bootstrap_replicates": 10000, "scope": "development, descriptive not final evidence"}


def audit_predictions(predictions, rows):
    if len(predictions) != len(rows):
        raise ValueError("Incomplete predictions")
    for p, r in zip(predictions, rows, strict=True):
        if (any(p[k] != r[k] for k in ("id", "task", "answer"))
                or p["prediction"] != classify(p["scores"])
                or p["prompt_sha256"] != hashlib.sha256(prompt_for(r).encode()).hexdigest()):
            raise ValueError("Prediction audit mismatch")


def compare(frozen, output, expected):
    plan, rows = verify_plan(frozen, expected)
    verified, summaries = {}, {}
    for arm in ("parent", "v1", "v2"):
        folder = output / arm
        summary = load(folder / "summary.json")
        spec = plan["models"][arm]
        if (summary["status"] != "completed" or summary["arm"] != arm
                or summary["plan_sha256"] != expected or summary["protocol"] != PROTOCOL
                or summary["adapter_sha256"] != spec["adapter_sha256"]
                or summary["predictions_sha256"] != sha256_file(folder / "predictions.jsonl")
                or summary["generation_sha256"] != sha256_file(folder / "generation.jsonl")):
            raise ValueError(f"Incomplete or changed model result: {arm}")
        predictions = read_jsonl(folder / "predictions.jsonl")
        audit_predictions(predictions, rows)
        if summarize(predictions, rows) != summary["tasks"]:
            raise ValueError("Summary differs from per-item scores")
        generation_rows = [r for r in rows if r["id"] in set(plan["generation_ids"])]
        generated = read_jsonl(folder / "generation.jsonl")
        if len(generated) != len(generation_rows):
            raise ValueError("Incomplete generation audit")
        for p, r in zip(generated, generation_rows, strict=True):
            if (any(p[k] != r[k] for k in ("id", "task", "answer"))
                    or p["prediction"] != generation_label(p["response"], p["truncated"])
                    or not 1 <= p["output_tokens"] <= plan["generation_max_new_tokens"]
                    or (p["truncated"] and p["output_tokens"] != plan["generation_max_new_tokens"])
                    or p["prompt_sha256"] != hashlib.sha256(prompt_for(r).encode()).hexdigest()):
                raise ValueError("Raw generation reparse mismatch")
        if generation_counts(generated) != summary["free_generation"]:
            raise ValueError("Generation counts differ from raw outputs")
        verified[arm], summaries[arm] = predictions, summary
    if len({s["gpu"] for s in summaries.values()}) != 1:
        raise ValueError("Models were scored on different GPU types")
    comparisons = {}
    for arm in ("v1", "v2"):
        if all(a["scores"] == b["scores"] for a, b in zip(verified["parent"], verified[arm], strict=True)):
            raise ValueError("Adapter appears inactive: every score equals parent")
        comparisons[arm] = {task: paired([p for p in verified["parent"] if p["task"] == task],
                                        [p for p in verified[arm] if p["task"] == task]) for task in TASKS}
    result = {"status": "audited", "plan_sha256": expected, "protocol": PROTOCOL,
              "scores": {a: s["tasks"] for a, s in summaries.items()},
              "free_generation": {a: s["free_generation"] for a, s in summaries.items()},
              "paired": comparisons, "final_test_opened": False,
              "interpretation": "Stage 0 development baseline only. No Navi v3 model has been trained."}
    if (output / "comparison.json").exists():
        raise ValueError("Comparison already exists")
    write_json(output / "comparison.json", result)
    print(json.dumps({"status": "audited", "paired": comparisons,
                      "free_generation": result["free_generation"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    seed = sub.add_parser("seed")
    seed.add_argument("--root", type=Path, default=Path.cwd())
    seed.add_argument("--output", type=Path, required=True)
    pack = sub.add_parser("package")
    pack.add_argument("--root", type=Path, default=Path.cwd())
    pack.add_argument("--seed", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--bundle", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--seed-sha256", required=True)
    prep.add_argument("--repair", type=Path, required=True)
    prep.add_argument("--knowledge", type=Path, required=True)
    for name in ("run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--frozen", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
        if name == "run":
            p.add_argument("--arm", choices=("parent", "v1", "v2"), required=True)
    args = parser.parse_args()
    if args.mode == "seed":
        prepare_seed(args.root, args.output)
    elif args.mode == "package":
        package(args.root, args.seed, args.output)
    elif args.mode == "prepare":
        prepare_remote(args.bundle, args.output, args.seed_sha256, args.repair, args.knowledge)
    elif args.mode == "run":
        run_arm(args.frozen, args.output, args.arm, args.plan_sha256)
    else:
        compare(args.frozen, args.output, args.plan_sha256)


if __name__ == "__main__":
    main()
