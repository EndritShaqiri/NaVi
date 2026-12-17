"""Freeze deterministic, evaluation-only midway and final-public splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from navisec.generate_verified import write_jsonl
from navisec.prepare_public import sha256_file


def hash_rank(value: str) -> str:
    return hashlib.sha256(("navi-midway-eval-v1:" + value).encode("utf-8")).hexdigest()


def read_cti(path: Path, task: str) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    output = []
    for row in rows:
        answer = row["GT"].strip().upper()
        if task == "cti_mcq" and answer not in {"A", "B", "C", "D"}:
            continue
        if task == "cti_rcm" and not answer.startswith("CWE-"):
            continue
        output.append({"id": task + ":" + hashlib.sha256((row["URL"] + row["Prompt"]).encode()).hexdigest()[:20],
                       "task": task, "prompt": row["Prompt"],
                       "question_text": row["Question"] if task == "cti_mcq" else row["Description"],
                       "answer": answer, "source_url": row["URL"]})
    return output


def read_seceval(path: Path) -> list[dict]:
    output = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        answer = str(row["answer"]).strip().upper()
        if not answer or any(letter not in "ABCD" for letter in answer) or len(set(answer)) != len(answer):
            continue
        answer = "".join(sorted(answer))
        choices = "\n".join(row["choices"])
        prompt = ("Answer the following cybersecurity question. One or more choices may be correct. "
                  "Give a brief justification, then put only the correct choice letters in alphabetical order "
                  "on the final line, with no separators or other text.\n"
                  + row["question"] + "\n" + choices)
        output.append({"id": "seceval:" + row["id"], "task": "seceval", "prompt": prompt,
                       "question_text": row["question"], "answer": answer, "source_url": row.get("source", "")})
    return output


def split_eval(rows: list[dict], midway_count: int = 100) -> tuple[list[dict], list[dict]]:
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate evaluation IDs")
    if len(rows) < midway_count:
        raise ValueError("Not enough evaluation questions")
    ordered = sorted(rows, key=lambda row: hash_rank(row["id"]))
    return ordered[:midway_count], ordered[midway_count:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/eval_raw"))
    parser.add_argument("--output", type=Path, default=Path("data/eval"))
    args = parser.parse_args()
    files = {
        "cti_mcq": args.input / "cti-mcq.tsv",
        "cti_rcm": args.input / "cti-rcm.tsv",
        "seceval": args.input / "seceval_questions.json",
    }
    sources = {
        "cti_mcq": read_cti(files["cti_mcq"], "cti_mcq"),
        "cti_rcm": read_cti(files["cti_rcm"], "cti_rcm"),
        "seceval": read_seceval(files["seceval"]),
    }
    midway: list[dict] = []
    later: list[dict] = []
    counts = {}
    for task, rows in sources.items():
        first, rest = split_eval(rows)
        midway.extend(first)
        later.extend(rest)
        counts[task] = {"midway": len(first), "held_back": len(rest), "raw_sha256": sha256_file(files[task])}
    write_jsonl(args.output / "midway_public.jsonl", midway)
    write_jsonl(args.output / "later_public.jsonl", later)
    manifest = {"selection": "SHA256 rank of task-specific IDs with navi-midway-eval-v1 seed", "counts": counts}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
