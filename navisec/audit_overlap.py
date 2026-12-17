"""Audit post-training prompt overlap with evaluation questions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from navisec.prepare_public import read_jsonl


WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def normalized_words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def shingles(words: list[str], size: int = 4) -> set[tuple[str, ...]]:
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def audit(training: list[dict], evaluation: list[dict], threshold: float = 0.6) -> list[dict]:
    """Find high-overlap training prompts; these flags require manual inspection."""
    train_texts: list[str] = []
    train_shingles: list[set[tuple[str, ...]]] = []
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for row in training:
        text = " ".join(message["content"] for message in row["messages"] if message["role"] == "user")
        words = normalized_words(text)
        train_texts.append(" ".join(words))
        grams = shingles(words)
        train_shingles.append(grams)
        for gram in grams:
            inverted[gram].append(len(train_texts) - 1)

    findings: list[dict] = []
    for item in evaluation:
        question = " ".join(normalized_words(item["question_text"]))
        grams = shingles(normalized_words(item["question_text"]))
        candidate_counts: Counter[int] = Counter()
        for gram in grams:
            candidate_counts.update(inverted.get(gram, []))
        for index, shared_count in candidate_counts.most_common(20):
            other = train_texts[index]
            exact_containment = len(question) >= 50 and (question in other or other in question)
            union_count = len(grams | train_shingles[index])
            similarity = shared_count / union_count if union_count else 0.0
            if exact_containment or similarity >= threshold:
                findings.append({
                    "eval_id": item["id"],
                    "train_id": training[index]["id"],
                    "train_source": training[index]["source_id"],
                    "jaccard_4gram": round(similarity, 3),
                    "exact_containment": exact_containment,
                })
    return findings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/curated/shared_train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval/midway_public.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/eval/overlap_audit.json"))
    args = parser.parse_args()
    train = read_jsonl(args.train)
    evaluation = read_jsonl(args.eval)
    findings = audit(train, evaluation)
    report = {"train_count": len(train), "eval_count": len(evaluation), "flagged_pairs": len(findings),
              "method": "exact containment or 4-word-shingle Jaccard >= 0.6; flags are not proof of contamination",
              "findings": findings}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "findings"}, indent=2))


if __name__ == "__main__":
    main()
