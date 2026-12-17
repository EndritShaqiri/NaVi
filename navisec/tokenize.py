"""Tokenize Qwen conversations with explicit, versioned loss masks."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from navisec.prepare_public import read_jsonl

LOSS_MODES = ("all-assistant-v1", "final-response-v1")


def chat_ids(tokenizer, messages: list[dict], **kwargs) -> list[int]:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=False, **kwargs)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    return ids[0] if ids and isinstance(ids[0], list) else ids


def final_response_labels(input_ids: list[int], prompt_ids: list[int], end_id: int) -> list[int]:
    """Mask the actual inference prefix, including the empty reasoning prefill."""
    boundary = len(prompt_ids)
    if not prompt_ids or input_ids[:boundary] != prompt_ids:
        raise ValueError("Training/inference token prefix mismatch")
    try:
        end = input_ids.index(end_id, boundary)
    except ValueError as error:
        raise ValueError("Final response has no end token") from error
    if end == boundary:
        raise ValueError("Final response has no content tokens")
    return [-100] * boundary + input_ids[boundary:end + 1] + [-100] * (len(input_ids) - end - 1)


def assistant_labels(input_ids: list[int], start_id: int, end_id: int, assistant_header: list[int]) -> list[int]:
    labels = [-100] * len(input_ids)
    starts = [index for index, token in enumerate(input_ids) if token == start_id]
    if not starts:
        raise ValueError("No chat message starts found")
    assistant_turns = 0
    for position, start in enumerate(starts):
        try:
            end = input_ids.index(end_id, start + 1)
        except ValueError as error:
            raise ValueError("Unclosed chat message") from error
        if position + 1 < len(starts) and starts[position + 1] < end:
            raise ValueError("Nested chat message start in content")
        content_start = start + 1 + len(assistant_header)
        if input_ids[start + 1:content_start] == assistant_header:
            assistant_turns += 1
            for index in range(content_start, end + 1):
                labels[index] = input_ids[index]
    if assistant_turns == 0 or all(token == -100 for token in labels):
        raise ValueError("No assistant tokens selected")
    return labels


def tokenize_row(tokenizer, row: dict, max_length: int = 4096,
                 loss_mode: str = "all-assistant-v1") -> dict:
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"Unknown loss mode: {loss_mode}")
    messages = row["messages"]
    dialogue = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if not dialogue or [item["role"] for item in dialogue] != ["user", "assistant"] * (len(dialogue) // 2):
        raise ValueError(f"Invalid alternating roles for {row['id']}")
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty/non-text content for {row['id']}")
        if re.search(r"<\|(?:im_start|im_end|endoftext)\|>", content):
            raise ValueError(f"Chat control token in content for {row['id']}")
        if loss_mode == "final-response-v1" and (
            "<think>" in content or "</think>" in content or message.get("reasoning_content")
        ):
            raise ValueError(f"Explicit reasoning is not supported in no-thinking repair: {row['id']}")
    input_ids = chat_ids(tokenizer, messages, add_generation_prompt=False)
    if len(input_ids) > max_length:
        raise ValueError(f"Overlength example {row['id']}: {len(input_ids)} > {max_length}")
    start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if loss_mode == "final-response-v1":
        prompt_ids = chat_ids(tokenizer, messages[:-1], add_generation_prompt=True)
        labels = final_response_labels(input_ids, prompt_ids, end)
    else:
        header = tokenizer.encode("assistant\n", add_special_tokens=False)
        labels = assistant_labels(input_ids, start, end, header)
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/curated/shared_train.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lengths: list[int] = []
    too_long = Counter()
    failures = Counter()
    for row in read_jsonl(args.input):
        try:
            encoded = tokenize_row(tokenizer, row, args.max_length)
            lengths.append(len(encoded["input_ids"]))
        except ValueError as error:
            if "Overlength" in str(error):
                too_long[row["topic"]] += 1
            else:
                failures[str(error)] += 1
    lengths.sort()
    print(json.dumps({
        "total": len(lengths) + sum(too_long.values()) + sum(failures.values()),
        "accepted": len(lengths),
        "overlength_by_topic": dict(too_long),
        "other_failures": dict(failures),
        "p50_tokens": lengths[len(lengths) // 2] if lengths else None,
        "p95_tokens": lengths[int(len(lengths) * 0.95)] if lengths else None,
        "max_tokens": lengths[-1] if lengths else None,
    }, indent=2))


if __name__ == "__main__":
    main()
