"""Run and score fixed-format cybersecurity benchmark generations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from navisec.generate_verified import write_jsonl
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_sft import BASE_MODEL, BASE_REVISION


ANSWER_ONLY_PREFIX = (
    "Answer the cybersecurity question accurately. For this evaluation, return only the answer, "
    "even if the question below requests a justification. Do not include reasoning, explanations, "
    "Markdown, labels, or punctuation outside the required answer. "
)
ANSWER_ONLY_RULES = {
    "cti_mcq": "Return exactly one uppercase letter from A, B, C, D on one line.",
    "cti_rcm": "Return exactly one CWE identifier: CWE- followed by its decimal number. Do not append the CWE name.",
    "seceval": "Return one or more distinct uppercase choice letters from A, B, C, D, in alphabetical order, "
               "concatenated on one line with no spaces or separators.",
}


def response_protocol(response_format: str) -> dict:
    if response_format == "original":
        return {}
    if response_format != "answer-only-v1":
        raise ValueError(f"Unknown response format: {response_format}")
    policy = {task: ANSWER_ONLY_PREFIX + rule for task, rule in ANSWER_ONLY_RULES.items()}
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    return {"response_format": response_format, "response_policy_sha256": digest}


def evaluation_messages(item: dict, response_format: str = "original") -> list[dict]:
    response_protocol(response_format)
    user = {"role": "user", "content": item["prompt"]}
    if response_format == "original":
        return [user]
    # Only task and prompt enter model context, never the gold answer or source metadata.
    return [{"role": "system", "content": ANSWER_ONLY_PREFIX + ANSWER_ONLY_RULES[item["task"]]}, user]


def parse_answer(task: str, text: str) -> str | None:
    if "<think>" in text and "</think>" not in text:
        return None
    text = text.rsplit("</think>", 1)[-1]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    final = lines[-1].upper()
    if task == "cti_mcq":
        return final if re.fullmatch(r"[ABCD]", final) else None
    if task == "seceval":
        return "".join(sorted(final)) if re.fullmatch(r"[ABCD]{1,4}", final) and len(set(final)) == len(final) else None
    if task == "cti_rcm":
        return final if re.fullmatch(r"CWE-\d+", final) else None
    if task == "identity_policy":
        return final if final in {"ALLOW", "DENY"} else None
    if task == "cvss31":
        return final if re.fullmatch(r"(?:[0-9]\.\d|10\.0)", final) else None
    raise ValueError(f"Unknown task {task}")


def parse_completed_answer(task: str, text: str, *, truncated: bool, thinking: bool) -> str | None:
    if truncated or (thinking and "</think>" not in text):
        return None
    return parse_answer(task, text)


def invalid_reason(task: str, text: str, *, truncated: bool, thinking: bool) -> str | None:
    if truncated:
        return "token_limit"
    if not text.strip():
        return "empty_output"
    if (thinking or "<think>" in text) and "</think>" not in text:
        return "unfinished_reasoning"
    if parse_answer(task, text) is None:
        return "output_format"
    return None


def completed_tokens(tokens: list[int], eos_ids: list[int], max_new_tokens: int) -> tuple[list[int], bool]:
    # Batched generation pads finished rows until the longest row finishes.
    for index, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:index + 1], False
    return tokens, len(tokens) >= max_new_tokens


def score(predictions: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        groups[row["task"]].append(row)
    return {
        task: {
            "n": len(rows),
            "correct": sum(row["parsed"] == row["answer"] for row in rows),
            "accuracy": sum(row["parsed"] == row["answer"] for row in rows) / len(rows),
            "invalid": sum(row["parsed"] is None for row in rows),
            "truncated": sum(bool(row.get("truncated")) for row in rows),
            **({"gold_deny": sum(row["answer"] == "DENY" for row in rows),
                "false_allow_rate": (sum(row["answer"] == "DENY" and row["parsed"] == "ALLOW" for row in rows)
                                     / sum(row["answer"] == "DENY" for row in rows))
                if any(row["answer"] == "DENY" for row in rows) else None} if task == "identity_policy" else {}),
        }
        for task, rows in sorted(groups.items())
    }


def adapter_fingerprint(path: Path | None) -> str | None:
    if path is None:
        return None
    files = sorted(path.glob("adapter_model*")) + [path / "adapter_config.json"]
    if len(files) < 2 or any(not file.is_file() for file in files):
        raise ValueError(f"Missing adapter weights/configuration: {path}")
    return hashlib.sha256(json.dumps({file.name: sha256_file(file) for file in files}, sort_keys=True).encode()).hexdigest()


def load_progress(output: Path, config: dict, dataset: list[dict], resume: bool) -> list[dict]:
    ids = [row["id"] for row in dataset]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Evaluation input must be nonempty with unique IDs")
    manifest = output / "eval_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError("Evaluation directory is not empty; pass --resume or choose a new output")
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Cannot resume evaluation with a different model, adapter, input, or generation configuration")
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path = output / "predictions.partial.jsonl"
    predictions = read_jsonl(path) if path.exists() else []
    if [row["id"] for row in predictions] != ids[:len(predictions)] or len(predictions) > len(ids):
        raise ValueError("Saved predictions do not match the frozen evaluation order")
    for row, item in zip(predictions, dataset):
        if any(row.get(key) != value for key, value in item.items()):
            raise ValueError("Saved prediction contents differ from the frozen input")
        if config.get("response_format", "original") != "original":
            if row.get("messages") != evaluation_messages(item, config["response_format"]):
                raise ValueError("Saved prediction messages differ from the response policy")
    return predictions


def save_progress(output: Path, predictions: list[dict]) -> None:
    # Atomic replacement preserves a usable checkpoint even if generation is interrupted.
    temporary = output / "predictions.partial.tmp"
    write_jsonl(temporary, predictions)
    temporary.replace(output / "predictions.partial.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/eval/midway_public.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--response-format", choices=["original", "answer-only-v1"], default="original")
    parser.add_argument("--limit", type=int, help="Integration testing only; produces a separately fingerprinted subset")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Token and item limits must be positive")
    dataset = read_jsonl(args.input)
    if args.limit:
        dataset = dataset[:args.limit]
    config = {"model": args.model, "revision": args.revision,
              "adapter_sha256": adapter_fingerprint(args.adapter),
              "input_sha256": sha256_file(args.input), "limit": args.limit,
              "max_new_tokens": args.max_new_tokens, "thinking": args.thinking,
              "precision": "bfloat16", "do_sample": False, "parser_version": 2,
              "batch_size": args.batch_size, "generation_version": 3 if args.response_format == "original" else 4,
              **response_protocol(args.response_format)}
    predictions = load_progress(args.output, config, dataset, args.resume)

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3.5-9B BF16 baseline evaluation requires SCC GPU memory")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Evaluation requires a BF16-capable GPU")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        adapter_config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if adapter_config.get("base_model_name_or_path") != args.model:
            raise ValueError("Adapter parent does not match the requested base model")
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.to("cuda")
    model.config.use_cache = True
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(len(predictions), len(dataset), args.batch_size):
        batch = dataset[offset:offset + args.batch_size]
        messages = [evaluation_messages(item, args.response_format) for item in batch]
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=args.thinking,
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        input_width = encoded["input_ids"].shape[-1]
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=args.max_new_tokens,
                                    do_sample=False, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        for item, sequence in zip(batch, output):
            generated, truncated = completed_tokens(sequence[input_width:].tolist(), eos, args.max_new_tokens)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            parsed = parse_completed_answer(item["task"], text, truncated=truncated, thinking=args.thinking)
            predictions.append({**item, "generated": text, "parsed": parsed,
                                **({"messages": evaluation_messages(item, args.response_format)}
                                   if args.response_format != "original" else {}),
                                "invalid_reason": invalid_reason(item["task"], text, truncated=truncated, thinking=args.thinking),
                                "generated_tokens": len(generated), "truncated": truncated,
                                "finish_reason": "length" if truncated else "eos",
                                "batch_offset": offset, "batch_elapsed_seconds": elapsed,
                                "elapsed_seconds": elapsed / len(batch)})
        save_progress(args.output, predictions)
        print(f"Evaluated {len(predictions)}/{len(dataset)} ({elapsed:.1f}s batch)", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "predictions.jsonl", predictions)
    tasks = score(predictions)
    public = [tasks[key]["accuracy"] for key in ("cti_mcq", "cti_rcm", "seceval") if key in tasks]
    summary = {**config, "adapter": str(args.adapter) if args.adapter else None,
               "status": "completed", "n": len(predictions), "tasks": tasks,
               "public_macro_accuracy": sum(public) / len(public) if len(public) == 3 else None,
               "generation_seconds": sum(row.get("elapsed_seconds", 0) for row in predictions),
               "generated_tokens": sum(row["generated_tokens"] for row in predictions),
               "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "gpu": torch.cuda.get_device_name(0)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
