"""Build benchmark-screened, source-associated MCQs for a bounded GRPO pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from navisec.choice_panel import prompt_for, write_json
from navisec.generate_verified import write_jsonl
from navisec.knowledge_full import SPEC
from navisec.knowledge_pilot import document
from navisec.prepare_public import digest, read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex
from navisec.v3_data import clean, order
from navisec.v3_sources import attack_records, cwe_records, ATTACK_HASH, CWE_HASH

SEED = 20261209


def partition(group):
    return "dev" if int(order("split:" + group)[:8], 16) % 20 == 0 else "train"


def mcq(key, question, choices, correct, groups, topic, source, evidence):
    choices = [clean(x) for x in choices]
    correct = clean(correct)
    if len(choices) != 4 or len({x.casefold() for x in choices}) != 4 or correct not in choices:
        raise ValueError("Expected four distinct choices with one correct answer")
    rng = random.Random(digest(str(SEED) + key))
    rng.shuffle(choices)
    splits = {partition(g) for g in groups}
    if len(splits) != 1:
        raise ValueError("Cross-partition source dependency")
    row = {"id": "grpo:" + digest(key)[:24], "question_text": question, "choices": choices,
           "answer": "ABCD"[choices.index(correct)], "topic": topic, "source": source,
           "source_groups": sorted(set(groups)), "assigned_split": splits.pop(),
           "evidence": evidence, "evidence_sha256": digest(evidence)}
    row["prompt"] = [{"role": "user", "content": prompt_for(row)}]
    return row


def validate(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty data or duplicate IDs")
    prompts = set()
    for r in rows:
        if (r["answer"] not in "ABCD" or len(r["answer"]) != 1 or len(r["choices"]) != 4
                or len({clean(x).casefold() for x in r["choices"]}) != 4
                or any(not clean(x) for x in r["choices"])
                or r["prompt"] != [{"role": "user", "content": prompt_for(r)}]
                or not r["source_groups"] or digest(r["evidence"]) != r["evidence_sha256"]
                or {partition(g) for g in r["source_groups"]} != {r["assigned_split"]}):
            raise ValueError("Malformed GRPO example")
        key = clean(r["question_text"]).casefold()
        if key in prompts:
            raise ValueError("Duplicate question stem")
        prompts.add(key)
    return rows


def catalog_rows(records, audit):
    pools = defaultdict(list)
    for r in records:
        if r["type"] not in {"attack_explanation", "weakness_explanation"}:
            continue
        if r["title"].casefold() in r["answer"].casefold():
            audit["answer_name_in_excerpt"] += 1
            continue
        pools[(r["kind"], partition("official:" + r["group"]))].append(r)
    for pool in pools.values():
        stop = {"this", "that", "with", "from", "which", "have", "does", "such", "other", "only", "when", "product", "code"}
        def terms(text):
            return set(re.findall(r"[a-z]{4,}", text.lower())) - stop
        frequencies = Counter(w for x in pool for w in terms(x["answer"]))
        weights = {w: math.log(1 + len(pool) / n) for w, n in frequencies.items()}
        def similarity(left, right):
            union = left | right
            return sum(weights.get(w, 1.) for w in left & right) / max(1., sum(weights.get(w, 1.) for w in union))
        for r in pool:
            # Same-type nearby distractors, but never duplicate titles or another partition.
            target_terms = terms(r["answer"])
            title_terms = terms(r["title"])
            rivals = [x for x in pool if x["group"] != r["group"]
                      and x["title"].casefold() != r["title"].casefold()
                      and x["title"].casefold() not in r["answer"].casefold()
                      and .4 <= len(x["title"].split()) / len(r["title"].split()) <= 2.5
                      and len(title_terms & terms(x["title"])) / max(1, len(title_terms | terms(x["title"]))) < .65
                      and similarity(target_terms, terms(x["answer"])) < .70]
            rivals.sort(key=lambda x: (-similarity(target_terms, terms(x["answer"])),
                                      digest(r["key"] + x["key"])))
            selected, titles = [], {r["title"].casefold()}
            for x in rivals:
                if x["title"].casefold() not in titles:
                    selected.append(x)
                    titles.add(x["title"].casefold())
                if len(selected) == 3:
                    break
            if len(selected) != 3:
                audit["insufficient_same_split_distractors"] += 1
                continue
            yield mcq(r["key"], "Which catalog entry is described by this official excerpt?\n\n" + r["answer"],
                      [r["title"], *[x["title"] for x in selected]], r["title"],
                      ["official:" + x["group"] for x in [r, *selected]], "cybersecurity", r["url"], r["answer"])


def build(root, output):
    import pyarrow.parquet as pq
    if output.exists():
        raise ValueError("Preserve existing candidate bundle")
    raw_path = root / "data/eval_raw/cti-mcq.tsv"
    with raw_path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f, delimiter="\t"))
    protected = [{"id": f"cti:{i}", "question_text": r["Question"]} for i, r in enumerate(raw)]
    tiny_path = root / "data/v3/baseline_seed_v1/tiny_stems.json"
    protected += [{"id": f"tiny:{i}", "question_text": x}
                  for i, x in enumerate(json.loads(tiny_path.read_text())["stems"])]
    blocked = {document(r["URL"]) for r in raw}
    audit = Counter()
    records = list(attack_records(root / "tmp/v3_official_attack.json", blocked, audit))
    records += list(cwe_records(root / "tmp/v3_official_cwe.zip", blocked, audit))
    candidates = list(catalog_rows(records, audit))
    sciq = root / "tmp/knowledge_full_sciq_train.parquet"
    if sha256_file(sciq) != SPEC["sciq_train"][1]:
        raise ValueError("Pinned SciQ train changed")
    for i, r in enumerate(pq.read_table(sciq).to_pylist()):
        evidence = r["support"].strip()
        choices = [r["correct_answer"], *(r[f"distractor{j}"] for j in (1, 2, 3))]
        if (len(evidence.split()) < 35 or len({clean(c).casefold() for c in choices}) != 4
                or any(not clean(c) for c in choices)
                or re.search(r"\b(?:figure|diagram|above|below|table)\b", r["question"], re.I)):
            continue
        group = "sciq-source:" + digest(clean(evidence).casefold())
        candidates.append(mcq(f"sciq:{i}", clean(r["question"]), choices, r["correct_answer"],
                              [group], "general_reasoning", SPEC["sciq_train"][2], evidence))
    index = OverlapIndex(protected, .45)
    kept, seen = [], set()
    for r in sorted(candidates, key=lambda x: digest(x["id"])):
        key = clean(r["question_text"]).casefold()
        if key in seen or index.matches(r["prompt"][0]["content"]) or index.matches(r["evidence"]):
            audit["duplicate_or_protected_overlap"] += 1
            continue
        seen.add(key)
        kept.append(r)
    validate(kept)
    output.mkdir(parents=True)
    write_jsonl(output / "candidates.jsonl", kept)
    write_jsonl(output / "protected_stems.jsonl", protected)
    write_json(output / "candidate_manifest.json", {
        "format": "navi_grpo_candidates_v1", "seed": SEED, "audit": dict(audit),
        "counts": dict(Counter(r["assigned_split"] + ":" + r["topic"] for r in kept)),
        "candidate_sha256": sha256_file(output / "candidates.jsonl"),
        "protected_sha256": sha256_file(output / "protected_stems.jsonl"),
        "source_hashes": {"attack": ATTACK_HASH, "cwe": CWE_HASH, "sciq_train": sha256_file(sciq),
                          "protected_cti": sha256_file(raw_path), "protected_tiny": sha256_file(tiny_path)},
        "license": "Noncommercial research only; SciQ CC-BY-NC-3.0; MITRE source notices required",
        "limitation": "Source-associated gold, not expert-audited distractor uniqueness; no semantic/pretraining independence claim"})


def freeze(bundle, baseline, baseline_sha, output):
    from transformers import AutoTokenizer
    from navisec.train_sft import BASE_MODEL, BASE_REVISION
    from navisec.v3_experiment import baseline_inputs, load
    if output.exists():
        raise ValueError("Preserve frozen data")
    plan, dev = baseline_inputs(baseline, baseline_sha)
    spec = load(bundle / "candidate_manifest.json")
    for name, key in (("candidates.jsonl", "candidate_sha256"), ("protected_stems.jsonl", "protected_sha256")):
        if sha256_file(bundle / name) != spec[key]:
            raise ValueError("Candidate fingerprint mismatch")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    index = OverlapIndex(read_jsonl(bundle / "protected_stems.jsonl") + dev, .45)
    pools, rejected = defaultdict(list), Counter()
    for r in validate(read_jsonl(bundle / "candidates.jsonl")):
        if index.matches(r["prompt"][0]["content"]) or index.matches(r["evidence"]):
            rejected["development_overlap"] += 1
            continue
        tokens = tokenizer.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if len(tokens) > 1536:
            rejected["prompt_too_long"] += 1
            continue
        pools[(r["assigned_split"], r["topic"])].append(r)
    parts = {}
    for split, cap in (("train", 800), ("dev", 100)):
        cyber = pools[(split, "cybersecurity")]
        general = pools[(split, "general_reasoning")]
        n = min(cap, len(cyber) // 2, len(general))
        if n < (100 if split == "train" else 8):
            raise ValueError(f"Insufficient independent {split} data: {n} general / {2*n} cyber")
        parts[split] = sorted(cyber[:2*n] + general[:n], key=lambda r: digest("mix:" + r["id"]))
    if {g for r in parts["train"] for g in r["source_groups"]} & {g for r in parts["dev"] for g in r["source_groups"]}:
        raise ValueError("Source leakage")
    output.mkdir(parents=True)
    for split, rows in parts.items():
        write_jsonl(output / (split + ".jsonl"), rows)
    write_json(output / "manifest.json", {"format": "navi_grpo_frozen_v1", "baseline_plan_sha256": baseline_sha,
        "candidate_manifest_sha256": sha256_file(bundle / "candidate_manifest.json"), "rejected": dict(rejected),
        "max_prompt_tokens": 1536, "license": spec["license"],
        "parts": {s: {"n": len(rs), "sha256": sha256_file(output / (s + ".jsonl")),
                      "topics": dict(Counter(r["topic"] for r in rs))} for s, rs in parts.items()}})
    print(json.dumps({"manifest_sha256": sha256_file(output / "manifest.json"), "counts": {s: len(rs) for s, rs in parts.items()}}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "freeze", "package"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--bundle", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--baseline-sha256")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "build":
        build(a.root, a.output)
    elif a.mode == "freeze":
        freeze(a.bundle, a.baseline.resolve(), a.baseline_sha256, a.output)
    else:
        package(a.root.resolve(), a.bundle, a.output)


def package(root, bundle, output):
    files = {p.relative_to(root).as_posix(): p for folder, pattern in
             (("navisec", "*.py"), ("tests", "test_*.py"), ("scripts", "scc_v3*.sh"))
             for p in (root / folder).glob(pattern)}
    files.update({"bundle/" + p.name: p for p in bundle.glob("*.json*")})
    for name in ("models/navi_v3.json", "NAVI_V3_GRPO_PLAN.md", "pyproject.toml",
                 "data/eval/choice_panel_v1/cti.jsonl", "data/eval/choice_panel_v1/cti_manifest.json",
                 "data/eval_raw/cti-mcq.tsv"):
        files[name] = root / name
    for source, target in (("tmp/v3_attack_LICENSE.txt", "provenance/ATTACK_LICENSE.txt"),
                           ("tmp/v3_cwe_terms.html", "provenance/CWE_TERMS.html")):
        files[target] = root / source
    manifest = {"format": "navi_scc_payload_v1", "files": {n: sha256_file(p) for n, p in sorted(files.items())}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("payload_manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"archive": str(output), "sha256": sha256_file(output), "bytes": output.stat().st_size}))


if __name__ == "__main__":
    main()
