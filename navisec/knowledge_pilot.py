"""Prepare a small, defensive, benchmark-screened multiple-choice SFT pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from navisec.choice_panel import LETTERS, prompt_for, score_model, write_json
from navisec.choice_panel_data import word_key
from navisec.evaluate import adapter_fingerprint
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import digest, read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex
from navisec.train_sft import BASE_MODEL, BASE_REVISION, validate_sft_splits, validate_training_rows


TRAIN_PER_TOPIC = 56
DEV_PER_TOPIC = 16
ARC_REPO = "https://huggingface.co/datasets/allenai/ai2_arc"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
OWASP = "https://cheatsheetseries.owasp.org/cheatsheets/"
SOURCES = {
    "logging": OWASP + "Logging_Cheat_Sheet.html",
    "authorization": OWASP + "Authorization_Cheat_Sheet.html",
    "mfa": OWASP + "Multifactor_Authentication_Cheat_Sheet.html",
    "secrets": OWASP + "Secrets_Management_Cheat_Sheet.html",
    "sbom": OWASP + "Dependency_Graph_SBOM_Cheat_Sheet.html",
    "tls": OWASP + "Transport_Layer_Security_Cheat_Sheet.html",
    "nist-ir": "https://csrc.nist.gov/pubs/sp/800/61/r3/final",
}
DEV_DOCS = {"tls", "nist-ir"}
EXPECTED_HASHES = {
    "arc_train": "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
    "arc_validation": "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    "tiny_audit": "256f81ffdd6e64699df096c02afafba33626bfca08baed484c275e351993f317",
}


def order(text: str) -> str:
    return digest(f"navi-knowledge-pilot-v1:{text}")


def read_defensive(path: Path) -> dict[str, list[dict]]:
    parts = {"train": [], "dev": []}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        split, doc, key, stem, *choices = [part.strip() for part in line.split("|")]
        if (split not in parts or doc not in SOURCES or (split == "dev") != (doc in DEV_DOCS)
                or not key or not stem or len(choices) != 4 or len({word_key(x) for x in choices}) != 4
                or any(not word_key(x) for x in choices)):
            raise ValueError(f"Invalid curated question at {path}:{number}")
        parts[split].append({"id": f"def:{doc}:{key}", "task": "defensive", "question_text": stem,
                             "choices": choices, "correct": choices[0], "source_url": SOURCES[doc],
                             "split_group": SOURCES[doc], "source_id": doc,
                             "license": "CC-BY-SA-4.0" if doc != "nist-ir" else "US NIST publication"})
    return parts


def read_arc(path: Path, split: str) -> list[dict]:
    import pyarrow.parquet as pq

    release = f"{ARC_REPO}/tree/{ARC_REVISION}/ARC-Challenge"
    rows = []
    for r in pq.read_table(path, columns=["id", "question", "choices", "answerKey"]).to_pylist():
        choices = r["choices"]["text"]
        labels = r["choices"]["label"]
        stem = r["question"].strip()
        if (len(choices) != 4 or len(labels) != 4 or len(set(labels)) != 4 or r["answerKey"] not in labels
                or len({word_key(c) for c in choices if word_key(c)}) != 4 or not word_key(stem)
                or any(x in stem for x in ("<|", "[figure]", "[diagram]"))):
            continue
        rows.append({"id": f"arc:{r['id']}", "task": "general", "question_text": stem,
                     "choices": choices, "correct": choices[labels.index(r["answerKey"])],
                     "source_url": release, "source_id": f"ARC-Challenge/{split}/{r['id']}",
                     "split_group": f"ARC-Challenge/{r['id']}", "license": "CC-BY-SA-4.0"})
    return rows


def document(url: str) -> str:
    parts = urlsplit(url)
    return (parts.netloc.removeprefix("www.") + parts.path.rstrip("/")).casefold()


def option_key(row: dict) -> tuple[str, ...]:
    return tuple(sorted(word_key(c) for c in row["choices"]))


def read_audit_inputs(cti: Path, tiny: Path) -> list[dict]:
    import pyarrow.parquet as pq

    with cti.open(encoding="utf-8-sig", newline="") as source:
        cti_rows = [{"id": f"cti:{i}", "question_text": r["Question"],
                     "choices": [r[f"Option {c}"] for c in LETTERS], "source_url": r["URL"]}
                    for i, r in enumerate(csv.DictReader(source, delimiter="\t"))]
    tiny_rows = [{"id": f"tiny:{i}", "question_text": r["question"], "choices": r["choices"]}
                 for i, r in enumerate(pq.read_table(tiny, columns=["question", "choices"]).to_pylist())]
    if len(cti_rows) != 2500 or len(tiny_rows) != 100:
        raise ValueError(f"Expected the complete 2500/100 benchmark inputs: {len(cti_rows)}/{len(tiny_rows)}")
    return cti_rows + tiny_rows


def select(candidates: list[dict], n: int, exclude: list[dict], blocked_docs: set[str],
           rejected: Counter) -> list[dict]:
    exact = {word_key(r["question_text"]) for r in exclude}
    choices = {option_key(r) for r in exclude}
    index = OverlapIndex(exclude, threshold=0.45)
    selected = []
    for r in sorted(candidates, key=lambda item: order(item["id"])):
        stem = word_key(r["question_text"])
        options = option_key(r)
        if document(r["source_url"]) in blocked_docs:
            rejected["same_benchmark_source_document"] += 1
        elif stem in exact or options in choices or index.matches(r["question_text"]):
            rejected["benchmark_or_prior_split_lexical_overlap"] += 1
        elif any(s["id"] == r["id"] for s in selected):
            rejected["duplicate_id"] += 1
        else:
            exact.add(stem)
            choices.add(options)
            selected.append(r)
        if len(selected) == n:
            break
    if len(selected) != n:
        raise ValueError(f"Only {len(selected)} of {n} eligible candidates; rejects={dict(rejected)}")
    return selected


def format_rows(rows: list[dict], *, sft: bool) -> list[dict]:
    formatted = []
    for pos, row in enumerate(rows):
        answer = LETTERS[pos % 4]
        choices = sorted((c for c in row["choices"] if c != row["correct"]),
                         key=lambda c: order(f"{row['id']}:{c}"))
        choices.insert(pos % 4, row["correct"])
        item = {k: v for k, v in row.items() if k != "correct"}
        item.update(answer=answer, choices=choices)
        if sft:
            item.update(topic=item["task"], validation_status="source_verified",
                        messages=[{"role": "user", "content": prompt_for(item)},
                                  {"role": "assistant", "content": answer}])
        formatted.append(item)
    return formatted


def build(args) -> None:
    inputs = {k: sha256_file(getattr(args, k)) for k in (*EXPECTED_HASHES, "defensive", "cti_audit")}
    if any(inputs[k] != v for k, v in EXPECTED_HASHES.items()):
        raise ValueError("Pinned public file hash differs")
    forbid = read_audit_inputs(args.cti_audit, args.tiny_audit)
    blocked = {document(r["source_url"]) for r in forbid if r.get("source_url")}
    defensive = read_defensive(args.defensive)
    general = {"train": read_arc(args.arc_train, "train"), "dev": read_arc(args.arc_validation, "validation")}
    selected = []
    reject = Counter()
    splits = {}
    outputs = {}
    for split, n in (("train", TRAIN_PER_TOPIC), ("dev", DEV_PER_TOPIC)):
        split_rows = []
        for family in (defensive, general):
            found = select(family[split], n, forbid + selected, blocked, reject)
            split_rows.extend(format_rows(found, sft=True))
            selected.extend(found)
        splits[split] = sorted(split_rows, key=lambda r: order(r["id"]))
    validate_training_rows(splits["train"], TRAIN_PER_TOPIC * 2)
    validate_training_rows(splits["dev"], DEV_PER_TOPIC * 2)
    validate_sft_splits(splits["train"], splits["dev"])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        write_jsonl(path, rows)
        outputs[name] = {"rows": len(rows), "sha256": sha256_file(path),
                         "topics": dict(Counter(r["task"] for r in rows)),
                         "answer_counts": dict(Counter(r["answer"] for r in rows))}
    write_json(args.output / "manifest.json", {
        "format": "navi_knowledge_pilot_v1", "model": BASE_MODEL, "revision": BASE_REVISION,
        "input_hashes": inputs, "arc_revision": ARC_REVISION, "sources": SOURCES, "splits": outputs,
        "audit": {"benchmark_rows": len(forbid), "benchmark_labels_used": False, "rejected": dict(reject),
                  "method": "Source URL, normalized stems/option sets, containment and 4-gram Jaccard >= .45",
                  "limitations": "Does not rule out paraphrases, related facts, or parent pretraining exposure."}})
    print(json.dumps(outputs, sort_keys=True))


def verify(bundle: Path, expected_manifest: str) -> dict:
    manifest = bundle / "manifest.json"
    if sha256_file(manifest) != expected_manifest:
        raise ValueError("Pilot input manifest hash differs")
    config = json.loads(manifest.read_text(encoding="utf-8"))
    if (config.get("format"), config.get("model"), config.get("revision")) != (
        "navi_knowledge_pilot_v1", BASE_MODEL, BASE_REVISION
    ):
        raise ValueError("Unexpected pilot manifest or base checkpoint")
    for split, count in (("train", TRAIN_PER_TOPIC), ("dev", DEV_PER_TOPIC)):
        path = bundle / f"{split}.jsonl"
        spec = config["splits"][split]
        if sha256_file(path) != spec["sha256"] or spec["rows"] != 2 * count:
            raise ValueError(f"Pilot split does not match manifest: {split}")
    return config


def score_development(bundle: Path, train: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    sft = json.loads((train / "run_manifest.json").read_text(encoding="utf-8"))
    adapter = train / "final_adapter"
    if (sft.get("status") != "completed" or not adapter_fingerprint(adapter)
            or not math.isfinite(sft["initial_dev_loss"]) or not math.isfinite(sft["best_metric"])
            or sft["train_sha256"] != sha256_file(bundle / "train.jsonl")
            or sft["dev_sha256"] != sha256_file(bundle / "dev.jsonl")):
        raise ValueError("No verified pilot adapter to reload")
    report = train.parent / "development"
    report.mkdir(exist_ok=False)
    dev = read_jsonl(bundle / "dev.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    stats = {}
    for name in ("parent", "navi"):
        if name == "navi":
            model = PeftModel.from_pretrained(model, str(adapter)).eval()
        predictions, checks = score_model(model, tokenizer, dev, qwen=True)
        write_jsonl(report / f"{name}_predictions.jsonl", predictions)
        stats[name] = {topic: {"total": len(subset), "correct": sum(p["answer"] == p["prediction"] for p in subset)}
                       for topic in ("defensive", "general")
                       if (subset := [p for p in predictions if p["task"] == topic])}
        stats[name]["smoke"] = checks["smoke"]
    write_json(report / "comparison.json", {"scores": stats, "adapter_sha256": adapter_fingerprint(adapter),
                                           "scope": "Pilot development only; not promotion or final evaluation."})
    print(json.dumps(stats, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("build")
    for arg in ("arc-train", "arc-validation", "tiny-audit", "cti-audit", "defensive", "output"):
        prep.add_argument(f"--{arg}", required=True, type=Path)
    for mode in ("verify", "score-dev"):
        command = sub.add_parser(mode)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        if mode == "score-dev":
            command.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "build":
        build(args)
    else:
        verify(args.bundle, args.manifest_sha256)
        if args.mode == "score-dev":
            score_development(args.bundle, args.train)


if __name__ == "__main__":
    main()
