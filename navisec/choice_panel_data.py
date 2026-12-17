"""Build a new evaluation-only defensive CTI-MCQ split for the choice panel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from navisec.audit_overlap import normalized_words
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex


LETTERS = "ABCD"
TARGET = 100
SEED = "navi-choice-panel-20261207-v1"
DEFENSIVE_STEM = re.compile(
    r"\b(?:mitigat\w*|countermeasures?|prevent\w*|defend\w*|detect\w*|"
    r"protect\w*|monitor\w*|harden\w*|remediat\w*)\b", re.I
)
OFFENSIVE_INTENT = re.compile(
    r"\b(?:bypass(?:ing)?|evad\w*|exploit development|payload|weaponiz\w*|shellcode)\b|"
    r"\b(?:how|why|what|which)\b.{0,120}\b(?:can|could|would|do|does|should)\b\s+"
    r"(?:an?\s+|the\s+)?(?:attackers?|adversar\w*|threat actors?|hackers?)\b|"
    r"\b(?:attackers?|adversar\w*|threat actors?|hackers?)\b.{0,50}\b(?:to|for)\s+"
    r"(?:evad\w*|avoid detection|compromis\w*|hid\w*)\b",
    re.I,
)
CODE_LIKE = re.compile(r"```|\b(?:curl|wget|nmap|msfconsole|metasploit|sqlmap)\s+-", re.I)


def read_cti(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            label = row["GT"].strip().upper()
            if label not in set(LETTERS):
                continue
            choices = [row[f"Option {letter}"].strip() for letter in LETTERS]
            stem = row["Question"].strip()
            if not stem or not all(choices) or len({c.casefold() for c in choices}) != 4:
                continue
            key = hashlib.sha256((row["URL"] + row["Prompt"]).encode()).hexdigest()[:20]
            rows.append({"id": f"cti_mcq:{key}", "question_text": stem, "choices": choices,
                         "answer": label, "source_url": row["URL"], "task": "defensive_cti_mcq"})
    return rows


def word_key(text: str) -> str:
    return " ".join(normalized_words(text))


def defensive_candidate(row: dict) -> bool:
    text = row["question_text"]
    return bool(DEFENSIVE_STEM.search(text)) and not (
        OFFENSIVE_INTENT.search(text) or CODE_LIKE.search(text + "\n" + "\n".join(row["choices"]))
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("review", "freeze"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reject-id", action="append", default=[])
    args = cli.parse_args()
    root = Path("data")
    original = root / "eval/redsage_v1/manifest.json"
    reserved = json.loads(original.read_text(encoding="utf-8"))["splits"]
    reserved_ids = set(reserved["development"]["ids"]) | set(reserved["final"]["ids"])
    earlier = [root / "eval" / name for name in (
        "midway_public.jsonl", "phase1_diagnostics.jsonl", "phase1_quick_diagnostics.jsonl",
    )]
    sft = [root / "redsage/repair_v1" / name for name in ("train.jsonl", "dev.jsonl")]
    raw = root / "eval_raw/cti-mcq.tsv"
    pool = read_cti(raw)
    excluded = {row["id"]: row["question_text"] for row in pool if row["id"] in reserved_ids}
    for path in earlier:
        for row in read_jsonl(path):
            stem = row.get("question_text") or row.get("prompt")
            if stem and word_key(stem):
                excluded[row["id"]] = stem
    old = OverlapIndex([{"id": key, "question_text": text} for key, text in excluded.items()])
    old_exact = {word_key(stem) for stem in excluded.values()}
    candidates = [row for row in pool if row["id"] not in excluded
                  and defensive_candidate(row) and word_key(row["question_text"]) not in old_exact
                  and not old.matches(row["question_text"])]
    candidate_index = OverlapIndex(candidates)
    by_stem: dict[str, set[str]] = {}
    for row in candidates:
        by_stem.setdefault(word_key(row["question_text"]), set()).add(row["id"])
    overlapping = set()
    for path in sft:
        for row in read_jsonl(path):
            for message in row["messages"]:
                content = message["content"]
                overlapping.update(candidate_index.matches(content))
                overlapping.update(by_stem.get(word_key(content), ()))

    reviewed_rejects = set(args.reject_id)
    if not reviewed_rejects.issubset({row["id"] for row in candidates}):
        raise ValueError("Review exclusions must be candidate IDs")
    selected = []
    seen = set()
    for row in sorted(candidates, key=lambda r: hashlib.sha256(
            f"{SEED}:{r['id']}".encode()).hexdigest()):
        stem = word_key(row["question_text"])
        if row["id"] in overlapping or row["id"] in reviewed_rejects or stem in seen:
            continue
        if any(hit in {r["id"] for r in selected} for hit in candidate_index.matches(row["question_text"])):
            continue
        selected.append(row)
        seen.add(stem)
        if len(selected) == TARGET:
            break
    if len(selected) != TARGET:
        raise ValueError(f"Only {len(selected)} eligible CTI items after screening")
    if args.mode == "review":
        for row in selected:
            options = " | ".join(row["choices"])
            print(f"{row['id']}  {row['question_text']}  [{options}]")
        return

    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "cti.jsonl"
    write_jsonl(path, selected)
    manifest = {"dataset": "defensive CTI-MCQ subset", "seed": SEED,
                "input_hashes": {str(p.as_posix()): sha256_file(p) for p in [raw, original, *earlier, *sft]},
                "reserved_guard": "Read only split IDs from manifest; no reserved answer or outcome used.",
                "overlap_method": "Prior IDs, exact normalized stems, and 4-word-shingle/containment checks.",
                "review_exclusions": sorted(reviewed_rejects),
                "selected_ids": [row["id"] for row in selected], "cti_sha256": sha256_file(path),
                "answer_counts": dict(Counter(row["answer"] for row in selected))}
    (args.output / "cti_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {len(selected)} CTI items; SHA256 {manifest['cti_sha256']}")


if __name__ == "__main__":
    main()
