"""Prepare a pinned, source-disjoint RedSage-Conv subset without model weights."""

from __future__ import annotations

import argparse
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from navisec.audit_overlap import normalized_words, shingles
from navisec.generate_verified import write_jsonl
from navisec.prepare_public import digest, normalized_prompt, read_jsonl, sha256_file
from navisec.tokenize import tokenize_row
from navisec.train_sft import BASE_MODEL, BASE_REVISION


DATASET = "RISys-Lab/RedSage-Conv"
REVISION = "83f21ef262314d49a2fa5df562ce80c20bb2eb09"
BLOCKED = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>|</?think>|ctibench|seceval", re.I)


class OverlapIndex:
    """Conservative lexical screening, not a proof of benchmark independence."""

    def __init__(self, rows: list[dict], threshold: float = 0.6):
        self.threshold = threshold
        self.texts = {}
        self.grams = {}
        self.short_questions = defaultdict(set)
        self.index = defaultdict(set)
        for row in rows:
            words = normalized_words(row["question_text"])
            if not words:
                raise ValueError("Empty evaluation question")
            key = row["id"]
            self.texts[key] = " ".join(words)
            self.grams[key] = shingles(words)
            if not self.grams[key]:
                self.short_questions[self.texts[key]].add(key)
            for gram in self.grams[key]:
                self.index[gram].add(key)

    def matches(self, text: str) -> list[str]:
        words = normalized_words(text)
        normalized = " ".join(words)
        grams = shingles(words)
        counts = Counter(key for gram in grams for key in self.index.get(gram, ()))
        hits = []
        for key, shared in counts.items():
            question = self.texts[key]
            containment = min(len(question), len(normalized)) >= 50 and (
                question in normalized or normalized in question
            )
            union = len(grams) + len(self.grams[key]) - shared
            if containment or (union and shared / union >= self.threshold):
                hits.append(key)
        # Short questions have no 4-grams; exact equality still needs screening.
        hits.extend(self.short_questions.get(normalized, ()))
        return sorted(set(hits))


class SourceGroups:
    """Join source titles and exact seed texts before assigning any split."""

    def __init__(self):
        self.parents = {}

    def root(self, key: str) -> str:
        self.parents.setdefault(key, key)
        parent = key
        while self.parents[parent] != parent:
            parent = self.parents[parent]
        while key != parent:
            next_key = self.parents[key]
            self.parents[key] = parent
            key = next_key
        return parent

    def add(self, keys: list[str]) -> None:
        roots = [self.root(key) for key in keys]
        if roots:
            target = min(roots)
            for root in roots:
                self.parents[root] = target


def source_keys(raw: dict) -> list[str]:
    keys = []
    for field in ("title", "seed_data"):
        value = raw.get(field)
        if isinstance(value, str) and value.strip():
            keys.append(field + ":" + digest(normalized_prompt(value)))
    return keys


def iter_source(files: list[Path], root: Path):
    for path in files:
        category = path.parent.relative_to(root).as_posix()
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            batches = pq.ParquetFile(path).iter_batches(batch_size=256)
            rows = (row for batch in batches for row in batch.to_pylist())
            for row in rows:
                yield row, category
        else:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line), category


def normalize(raw: dict, category: str, revision: str, group: str) -> dict:
    messages = raw.get("conversations")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("invalid_conversation")
    has_system = isinstance(messages[0], dict) and messages[0].get("role") == "system"
    dialogue = messages[1:] if has_system else messages
    if len(dialogue) < 2 or len(dialogue) % 2:
        raise ValueError("invalid_conversation")
    roles = (["system"] if has_system else []) + ["user", "assistant"] * (len(dialogue) // 2)
    clean = []
    for role, message in zip(roles, messages):
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("invalid_roles")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty_content")
        if BLOCKED.search(text):
            raise ValueError("benchmark_or_control_marker")
        clean.append({"role": message["role"], "content": text.strip()})
    original_id = raw.get("id")
    if not isinstance(original_id, str) or not original_id.strip():
        raise ValueError("missing_source_id")
    return {
        "id": "redsage-" + digest(category + ":" + original_id)[:24],
        "original_id": original_id,
        "messages": clean,
        "topic": "cybersecurity",
        "category": category,
        "subcategory": raw.get("type"),
        "source_id": DATASET,
        "source_version": revision,
        "source_title": raw.get("title"),
        "license": "Not specified in public metadata; gated dataset terms apply",
        "teacher_model": "Llama-3.3-70B (as reported by RedSage authors)",
        "prompt_version": "original_redsage_conversation",
        "validation_status": "format_filtered_not_fact_checked",
        "split_group": digest(group),
    }


def prompt_keys(row: dict) -> set[str]:
    return {digest(normalized_prompt(message["content"]))
            for message in row["messages"] if message["role"] == "user"}


def split_for(group: str, seed: int, dev_fraction: float) -> str:
    fraction = int(digest(f"redsage-split:{seed}:{group}")[:16], 16) / 2**64
    return "dev" if fraction < dev_fraction else "train"


def prepare(files: list[Path], root: Path, tokenizer, evaluation: list[dict], *,
            train_count: int, dev_count: int, seed: int = 42, max_length: int = 4096,
            dev_fraction: float = 0.1, revision: str = REVISION, progress: bool = False) -> tuple[dict, dict]:
    if train_count < 1 or dev_count < 1 or not 0 < dev_fraction < 1:
        raise ValueError("Positive split sizes and a dev fraction in (0, 1) are required")
    if not evaluation:
        raise ValueError("Benchmark exclusions are required")
    groups = SourceGroups()
    for raw, _ in iter_source(files, root):
        groups.add(source_keys(raw))
    overlap = OverlapIndex(evaluation)
    seen_prompts, seen_ids = set(), set()
    heaps = {"train": [], "dev": []}
    limits = {"train": train_count, "dev": dev_count}
    stats = Counter()
    for raw, category in iter_source(files, root):
        stats["source_rows"] += 1
        if progress and stats["source_rows"] % 10000 == 0:
            print(json.dumps({"inspected": stats["source_rows"], "selected": {k: len(v) for k, v in heaps.items()}}), flush=True)
        keys = source_keys(raw)
        if not keys:
            stats["missing_source_group"] += 1
            continue
        try:
            row = normalize(raw, category, revision, groups.root(keys[0]))
        except ValueError as error:
            stats[str(error)] += 1
            continue
        prompts = prompt_keys(row)
        if row["id"] in seen_ids or seen_prompts & prompts:
            stats["duplicate_id_or_user_prompt"] += 1
            continue
        seen_ids.add(row["id"])
        seen_prompts.update(prompts)
        split = split_for(row["split_group"], seed, dev_fraction)
        heap = heaps[split]
        rank = int(digest(f"redsage-sample:{seed}:{row['id']}"), 16)
        # Only candidates that can enter the bottom-k sample need expensive checks.
        if len(heap) == limits[split] and rank >= -heap[0][0]:
            stats["not_competitive_not_tokenized"] += 1
            continue
        if any(overlap.matches(message["content"]) for message in row["messages"]):
            stats["benchmark_overlap_candidates"] += 1
            continue
        try:
            encoded = tokenize_row(tokenizer, row, max_length)
        except ValueError as error:
            if "Overlength" not in str(error):
                raise
            stats["overlength_candidates"] += 1
            continue
        row["token_count"] = len(encoded["input_ids"])
        row["assistant_token_count"] = sum(label != -100 for label in encoded["labels"])
        item = (-rank, row["id"], row)
        if len(heap) < limits[split]:
            heapq.heappush(heap, item)
        else:
            heapq.heapreplace(heap, item)
        stats["validated_candidates"] += 1
    result = {split: [item[2] for item in sorted(heap, key=lambda item: (-item[0], item[1]))]
              for split, heap in heaps.items()}
    for split, rows in result.items():
        if len(rows) != limits[split]:
            raise ValueError(f"Insufficient {split} data: {len(rows)}/{limits[split]}; audit={dict(stats)}")
    return result, dict(stats)


def summarize(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "source_groups": len({row["split_group"] for row in rows}),
        "categories": dict(Counter(row.get("category", "general") for row in rows)),
        "topics": dict(Counter(row["topic"] for row in rows)),
        "total_tokens": sum(row["token_count"] for row in rows),
        "assistant_tokens": sum(row["assistant_token_count"] for row in rows),
    }


def add_general(splits: dict, candidates: list[dict], count: int, tokenizer,
                evaluation: list[dict], max_length: int, seed: int) -> dict:
    if count < 0:
        raise ValueError("General count cannot be negative")
    overlap = OverlapIndex(evaluation)
    seen = set().union(*(prompt_keys(row) for rows in splits.values() for row in rows))
    stats = Counter()
    accepted = []
    for row in sorted(candidates, key=lambda row: digest(f"general:{seed}:{row['id']}")):
        if len(accepted) == count:
            break
        if row.get("topic") != "general":
            continue
        keys = prompt_keys(row)
        if keys & seen:
            stats["duplicate_prompt"] += 1
            continue
        if any(overlap.matches(message["content"]) for message in row["messages"]):
            stats["benchmark_overlap"] += 1
            continue
        try:
            encoded = tokenize_row(tokenizer, row, max_length)
        except ValueError as error:
            if "Overlength" not in str(error):
                raise
            stats["overlength"] += 1
            continue
        accepted.append({**row, "token_count": len(encoded["input_ids"]),
                         "assistant_token_count": sum(x != -100 for x in encoded["labels"])})
        seen.update(keys)
    if len(accepted) != count:
        raise ValueError(f"Only {len(accepted)} eligible general examples, expected {count}")
    splits["train"].extend(accepted)
    splits["train"].sort(key=lambda row: digest(f"train-order:{seed}:{row['id']}"))
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/redsage_conv"))
    parser.add_argument("--output", type=Path, default=Path("data/redsage/v1"))
    parser.add_argument("--download", action="store_true", help="Download the pinned snapshot using existing HF authentication")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--train-count", type=int, default=20000)
    parser.add_argument("--dev-count", type=int, default=500)
    parser.add_argument("--general-count", type=int, default=4000)
    parser.add_argument("--general-input", type=Path, default=Path("data/curated/shared_train.jsonl"))
    parser.add_argument("--exclude-eval", nargs="+", type=Path,
                        default=[Path("data/eval/midway_public.jsonl"), Path("data/eval/later_public.jsonl")])
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_count, args.dev_count, args.max_length) < 1 or args.general_count < 0:
        parser.error("Train/dev counts and max length must be positive; general count cannot be negative")
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision) or not re.fullmatch(r"[a-f0-9]{40}", args.model_revision):
        parser.error("Dataset and model revisions must be immutable 40-character commit hashes")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output is not empty; use a new version directory")
    if args.download:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import GatedRepoError

        try:
            snapshot_download(DATASET, repo_type="dataset", revision=args.revision,
                              local_dir=args.input, allow_patterns=["*.parquet", "README.md"])
        except GatedRepoError:
            parser.error("RedSage access unavailable. Approved HF account authentication is required; no data were prepared.")
        # An existing local_dir can retain files deleted in later dataset revisions.
        names = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=args.revision)
        files = sorted(args.input / name for name in names if name.endswith(".parquet"))
    else:
        files = sorted([*args.input.rglob("*.parquet"), *args.input.rglob("*.jsonl")])
    if not files:
        parser.error("No local RedSage JSONL/parquet files. --download requires approved HF access.")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    source_manifest_path = args.input / "source_manifest.json"
    source_manifest = None
    if source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("revision") != args.revision:
            parser.error("Source manifest revision differs from requested revision")
        actual = {path.relative_to(args.input).as_posix(): sha256_file(path) for path in files}
        if actual != source_manifest.get("files"):
            parser.error("Source files differ from the verified download manifest")
    evaluation = [row for path in args.exclude_eval for row in read_jsonl(path)]
    splits, stats = prepare(files, args.input, tokenizer, evaluation, train_count=args.train_count,
                            dev_count=args.dev_count, seed=args.seed, max_length=args.max_length,
                            revision=args.revision, progress=True)
    general_stats = add_general(splits, read_jsonl(args.general_input) if args.general_count else [],
                                args.general_count, tokenizer, evaluation, args.max_length, args.seed)
    manifest = {
        "format": "navi_redsage_v1", "dataset": DATASET, "revision": args.revision,
        "revision_verification": "Pinned HF snapshot download" if args.download else "Caller-supplied local files; revision not checked remotely",
        "verified_source_manifest_sha256": sha256_file(source_manifest_path) if source_manifest else None,
        "excluded_source_files": source_manifest.get("excluded_files", {}) if source_manifest else {},
        "model": args.model, "model_revision": args.model_revision, "seed": args.seed,
        "max_length": args.max_length, "dev_source_fraction": 0.1,
        "selection": "Fixed file/row order for deduplication, then bottom-k SHA256 rank per source-disjoint split",
        "grouping": "Connected components of normalized source titles and exact normalized seed texts",
        "screening": "All selected user/assistant turns: exact containment >=50 chars or 4-word Jaccard >=0.6",
        "limitations": "Lexical checks do not rule out semantic/pretraining overlap. Synthetic answers are not fact-checked. Review gated reuse terms before distribution.",
        "raw_files": {path.relative_to(args.input).as_posix(): sha256_file(path) for path in files},
        "eval_files": {str(path): sha256_file(path) for path in args.exclude_eval},
        "general_input_sha256": sha256_file(args.general_input) if args.general_count else None,
        "candidate_audit": stats, "general_audit": general_stats,
        "splits": {split: summarize(rows) for split, rows in splits.items()},
    }
    for split, rows in splits.items():
        path = args.output / f"{split}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][split]["sha256"] = sha256_file(path)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
