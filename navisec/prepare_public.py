"""Curate a fixed, deduplicated public-data core for the two SFT runs."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
from pathlib import Path
from typing import Iterable

from navisec.generate_verified import write_jsonl


BLOCKED_TEXT = re.compile(r"</?think>|<tool_call>|ctibench|seceval|ifeval", re.IGNORECASE)
SPACE = re.compile(r"\s+")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized_prompt(value: str) -> str:
    return SPACE.sub(" ", value.strip()).casefold()


def make_row(user: str, answer: str, source: str, license_name: str, source_revision: str) -> dict | None:
    if not isinstance(user, str) or not isinstance(answer, str):
        return None
    user = user.strip()
    answer = answer.strip()
    if not 30 <= len(user) <= 8000 or not 30 <= len(answer) <= 14000:
        return None
    if BLOCKED_TEXT.search(user) or BLOCKED_TEXT.search(answer):
        return None
    fingerprint = digest(normalized_prompt(user))
    return {
        "id": f"public-{fingerprint[:20]}",
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
        "topic": "general" if source.startswith("smoltalk") else "cybersecurity",
        "source_id": source,
        "source_version": source_revision,
        "license": license_name,
        "teacher_model": None,
        "prompt_version": "original",
        "validation_status": "format_filtered_not_fact_checked",
        "split_group": fingerprint,
    }


def make_conversation(messages: list[dict], source: str, source_revision: str) -> dict | None:
    if len(messages) < 2 or len(messages) % 2 or len(messages) > 8:
        return None
    if any(message.get("role") != ("user" if index % 2 == 0 else "assistant") for index, message in enumerate(messages)):
        return None
    contents = [message.get("content") for message in messages]
    if any(not isinstance(content, str) or len(content.strip()) < 20 or BLOCKED_TEXT.search(content) for content in contents):
        return None
    if sum(len(content) for content in contents) > 12000:
        return None
    prompts = "\n".join(normalized_prompt(contents[index]) for index in range(0, len(contents), 2))
    fingerprint = digest(prompts)
    return {
        "id": f"public-{fingerprint[:20]}",
        "messages": [{"role": message["role"], "content": message["content"].strip()} for message in messages],
        "topic": "general",
        "source_id": source,
        "source_version": source_revision,
        "license": "Apache-2.0 (SmolTalk Magpie-Ultra source)",
        "teacher_model": None,
        "prompt_version": "original",
        "validation_status": "format_filtered_not_fact_checked",
        "split_group": fingerprint,
    }


def trendyol_rows(path: Path, revision: str) -> Iterable[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            row = make_row(raw.get("user"), raw.get("assistant"), "Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "Apache-2.0", revision)
            if row:
                yield row


def smoltalk_rows(path: Path, revision: str) -> Iterable[dict]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=512, columns=["messages", "chat_template_kwargs", "source"]):
        for raw in batch.to_pylist():
            messages = raw["messages"]
            options = raw.get("chat_template_kwargs") or {}
            if options.get("enable_thinking") or options.get("python_tools") or options.get("xml_tools"):
                continue
            # Use one complete exchange so general-retention data does not dominate by tokens.
            row = make_conversation(messages[:2], raw.get("source") or "smoltalk2-magpie-ultra", revision)
            if row:
                yield row


def select(rows: Iterable[dict], count: int, seed: str) -> tuple[list[dict], dict[str, int]]:
    """Hash-rank distinct prompts to sample reproducibly without holding the source."""
    heap: list[tuple[int, str, dict]] = []
    seen: set[str] = set()
    inspected = accepted = 0
    for row in rows:
        inspected += 1
        key = row["split_group"]
        if key in seen:
            continue
        seen.add(key)
        accepted += 1
        rank = int(digest(seed + key), 16)
        item = (-rank, key, row)
        if len(heap) < count:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    if len(heap) < count:
        raise ValueError(f"Only {len(heap)} eligible unique records for requested {count}")
    chosen = [item[2] for item in heap]
    chosen.sort(key=lambda row: digest(seed + row["split_group"]))
    return chosen, {"eligible_rows_seen": inspected, "unique_prompts_seen": accepted, "selected": len(chosen)}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trendyol", type=Path, default=Path("data/raw/trendyol.jsonl"))
    parser.add_argument("--smoltalk", type=Path, default=Path("data/raw/smoltalk2_magpie_0.parquet"))
    parser.add_argument("--verified", type=Path, default=Path("data/verified"))
    parser.add_argument("--output", type=Path, default=Path("data/curated"))
    parser.add_argument("--trendyol-revision", default="main-unpinned")
    parser.add_argument("--smoltalk-revision", default="main-unpinned")
    args = parser.parse_args()

    trendyol, trend_stats = select(trendyol_rows(args.trendyol, args.trendyol_revision), 12000, "navi-trendyol-42")
    smoltalk, smol_stats = select(smoltalk_rows(args.smoltalk, args.smoltalk_revision), 4100, "navi-smoltalk-42")
    smol_train, smol_dev = smoltalk[:4000], smoltalk[4000:]
    policy = read_jsonl(args.verified / "policy_train.jsonl")
    cvss = read_jsonl(args.verified / "cvss_train.jsonl")
    if (len(policy), len(cvss)) != (1500, 500):
        raise ValueError("Expected 1,500 policy and 500 CVSS training records")
    shared = trendyol + smol_train + policy + cvss
    if len({row["split_group"] for row in shared}) != len(shared):
        raise ValueError("Duplicate prompt group in shared training data")
    write_jsonl(args.output / "shared_train.jsonl", shared)
    write_jsonl(args.output / "general_dev.jsonl", smol_dev)
    manifest = {
        "shared_train": len(shared),
        "general_dev": len(smol_dev),
        "sources": {
            "trendyol": {"sha256": sha256_file(args.trendyol), "revision": args.trendyol_revision, **trend_stats},
            "smoltalk2_magpie_shard0": {"sha256": sha256_file(args.smoltalk), "revision": args.smoltalk_revision, **smol_stats},
        },
        "note": "Teacher-generated identity and control slices are NOT included; public responses are not fact-checked.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
