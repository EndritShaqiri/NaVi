"""Run text-only BF16 LoRA SFT on the post-trained Qwen3.5-9B checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from importlib.metadata import PackageNotFoundError, version
from datetime import datetime, timezone
from pathlib import Path

from navisec.prepare_public import normalized_prompt, read_jsonl, sha256_file
from navisec.tokenize import LOSS_MODES, tokenize_row


BASE_MODEL = "Qwen/Qwen3.5-9B"
BASE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def write_manifest(path: Path, metadata: dict) -> None:
    if int(os.environ.get("RANK", "0")) == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)


def environment_versions() -> dict:
    result = {}
    for name in ("torch", "transformers", "peft", "accelerate", "datasets"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def validate_training_rows(rows: list[dict], expected: int) -> None:
    if expected < 1 or len(rows) != expected:
        raise ValueError(f"Expected {expected} training rows, found {len(rows)}")
    ids = [row["id"] for row in rows]
    prompts = [tuple(normalized_prompt(message["content"]) for message in row["messages"]
                     if message["role"] == "user") for row in rows]
    if len(set(ids)) != expected or len(set(prompts)) != expected:
        raise ValueError("Duplicate training IDs or conversations")
    for row in rows:
        if not isinstance(row.get("split_group"), str) or not row["split_group"]:
            raise ValueError(f"Missing source split group for {row['id']}")
        if row.get("validation_status") not in {
            "programmatically_verified", "format_filtered_not_fact_checked", "source_verified"
        }:
            raise ValueError(f"Unrecognized validation status for {row['id']}")


def validate_sft_splits(train: list[dict], dev: list[dict]) -> None:
    """A source can have several training conversations, but cannot cross splits."""
    for field in ("id", "split_group"):
        if {row[field] for row in train} & {row[field] for row in dev}:
            raise ValueError(f"Training/development overlap in {field}")
    def prompts(rows):
        return {normalized_prompt(message["content"]) for row in rows
                for message in row["messages"] if message["role"] == "user"}
    if prompts(train) & prompts(dev):
        raise ValueError("Training/development overlap in user prompts")


def checkpoint_options(has_dev: bool, interval: int, selection: str = "dev-loss") -> dict:
    if interval < 1:
        raise ValueError("Checkpoint interval must be positive")
    return {
        "eval_strategy": "steps" if has_dev else "no",
        "eval_steps": interval if has_dev else None,
        "save_strategy": "steps", "save_steps": interval,
        "load_best_model_at_end": has_dev and selection == "dev-loss",
        "metric_for_best_model": "eval_loss" if has_dev else None,
        "greater_is_better": False if has_dev else None,
        "prediction_loss_only": True,
        "per_device_eval_batch_size": 1,
    }


def reload_lora_checkpoint(model, checkpoint: str) -> None:
    adapters = list(model.peft_config)
    if len(adapters) != 1 or model.active_adapters != adapters:
        raise RuntimeError("Checkpoint reload requires exactly one active LoRA adapter")
    # Generic 'cuda' deserialization can target GPU 0 in every DDP worker.
    # CPU tensors are copied into the existing parameters on each worker's GPU.
    result = model.load_adapter(checkpoint, adapters[0], torch_device="cpu", is_trainable=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Incomplete adapter checkpoint reload: {result}")


def language_linear_names(model, torch) -> list[str]:
    names = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and ".language_model.layers." in name
    ]
    if not names or any("visual" in name or "vision" in name for name in names):
        raise RuntimeError("Could not safely identify Qwen language-only linear modules")
    return names


def collate(features: list[dict], pad_token_id: int, torch):
    length = max(len(feature["input_ids"]) for feature in features)
    result = {"input_ids": [], "attention_mask": [], "labels": []}
    for feature in features:
        padding = length - len(feature["input_ids"])
        result["input_ids"].append(feature["input_ids"] + [pad_token_id] * padding)
        result["attention_mask"].append(feature["attention_mask"] + [0] * padding)
        result["labels"].append(feature["labels"] + [-100] * padding)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--expected-count", type=int, default=20000)
    parser.add_argument("--dev", type=Path, help="Source-disjoint SFT development data, never final benchmark questions")
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2, help="Zero retains every checkpoint")
    parser.add_argument("--checkpoint-selection", choices=("dev-loss", "external"), default="dev-loss")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--checkpoint-fractions", help="Comma-separated epoch milestones; overrides interval saving/evaluation")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--loss-mode", choices=LOSS_MODES, default="all-assistant-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value for a bounded SCC smoke test")
    parser.add_argument("--dry-run", action="store_true", help="Validate and tokenize without model weights or GPU")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if args.gradient_accumulation < 1 or args.max_steps == 0 or args.max_steps < -1:
        parser.error("Accumulation must be positive; max-steps must be -1 or positive")
    if args.eval_steps < 1 or args.lora_rank < 1:
        parser.error("eval-steps and LoRA rank must be positive")
    if args.save_total_limit < 0 or not math.isfinite(args.epochs) or args.epochs <= 0:
        parser.error("save-total-limit must be nonnegative and epochs must be positive")
    fractions = sorted(set(float(x) for x in args.checkpoint_fractions.split(","))) if args.checkpoint_fractions else []
    if any(not math.isfinite(x) or not 0 < x <= args.epochs for x in fractions):
        parser.error("Checkpoint fractions must lie in (0, epochs]")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume_from_checkpoint:
        parser.error("Output is not empty; use a new run directory or --resume-from-checkpoint")
    previous_manifest = args.output / "run_manifest.json"
    if args.resume_from_checkpoint:
        if not args.resume_from_checkpoint.is_dir() or not previous_manifest.is_file():
            parser.error("Resume requires an existing checkpoint and run_manifest.json")
        previous = json.loads(previous_manifest.read_text(encoding="utf-8"))
        if previous.get("loss_mode", "all-assistant-v1") != args.loss_mode:
            parser.error("Resume configuration mismatch: loss_mode")
        for key, value in {"train_sha256": sha256_file(args.train), "model": args.model,
                           "revision": args.revision, "seed": args.seed, "max_length": args.max_length,
                           "learning_rate": args.learning_rate, "gradient_accumulation": args.gradient_accumulation,
                           "max_steps": args.max_steps, "world_size": int(os.environ.get("WORLD_SIZE", "1"))}.items():
            if previous.get(key) != value:
                parser.error(f"Resume configuration mismatch: {key}")
        if previous.get("dev_sha256") != (sha256_file(args.dev) if args.dev else None):
            parser.error("Resume configuration mismatch: dev_sha256")
        if previous.get("eval_steps", 100) != args.eval_steps:
            parser.error("Resume configuration mismatch: eval_steps")
        if previous.get("lora_rank", 32) != args.lora_rank:
            parser.error("Resume configuration mismatch: lora_rank")
        for key, default in (("epochs", 1.0), ("save_total_limit", 2), ("checkpoint_selection_mode", "dev-loss")):
            value = args.checkpoint_selection if key == "checkpoint_selection_mode" else getattr(args, key)
            if previous.get(key, default) != value:
                parser.error(f"Resume configuration mismatch: {key}")
        if previous.get("checkpoint_fractions", []) != fractions:
            parser.error("Resume configuration mismatch: checkpoint_fractions")

    from transformers import AutoTokenizer

    rows = read_jsonl(args.train)
    validate_training_rows(rows, args.expected_count)
    dev_rows = read_jsonl(args.dev) if args.dev else []
    if args.dev:
        validate_training_rows(dev_rows, len(dev_rows))
        validate_sft_splits(rows, dev_rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenized = [tokenize_row(tokenizer, row, args.max_length, args.loss_mode) for row in rows]
    dev_tokenized = [tokenize_row(tokenizer, row, args.max_length, args.loss_mode) for row in dev_rows]
    active_tokens = sum(sum(label != -100 for label in item["labels"]) for item in tokenized)
    token_counts_by_topic: dict[str, dict[str, int]] = {}
    for row, item in zip(rows, tokenized):
        bucket = token_counts_by_topic.setdefault(row["topic"], {"rows": 0, "all_tokens": 0, "assistant_tokens": 0})
        bucket["rows"] += 1
        bucket["all_tokens"] += len(item["input_ids"])
        bucket["assistant_tokens"] += sum(label != -100 for label in item["labels"])
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "train_path": str(args.train.resolve()),
        "train_sha256": sha256_file(args.train),
        "dev_path": str(args.dev.resolve()) if args.dev else None,
        "dev_sha256": sha256_file(args.dev) if args.dev else None,
        "dev_rows": len(dev_rows),
        "dev_assistant_tokens": sum(sum(label != -100 for label in item["labels"]) for item in dev_tokenized),
        "eval_steps": args.eval_steps,
        "epochs": args.epochs,
        "save_total_limit": args.save_total_limit,
        "checkpoint_selection_mode": args.checkpoint_selection,
        "checkpoint_fractions": fractions,
        "rows": len(rows),
        "active_assistant_tokens": active_tokens,
        "total_tokens": sum(len(item["input_ids"]) for item in tokenized),
        "token_counts_by_topic": token_counts_by_topic,
        "model": args.model,
        "revision": args.revision,
        "max_length": args.max_length,
        "loss_mode": args.loss_mode,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "gradient_accumulation": args.gradient_accumulation,
        "max_steps": args.max_steps,
        "dry_run": args.dry_run,
        "status": "validated" if args.dry_run else "starting",
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "versions": environment_versions(),
        "implementation_sha256": {name: sha256_file(Path(__file__).with_name(name))
                                   for name in ("train_sft.py", "tokenize.py")},
        "resume_from_checkpoint": str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output / "run_manifest.json", metadata)
    if args.dry_run:
        print(json.dumps(metadata, indent=2))
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("BF16 training requires SCC CUDA GPUs; use --dry-run for local validation")
    # Bind each DDP worker before loading weights; seed before initializing LoRA.
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested GPU does not support BF16")
    set_seed(args.seed)
    metadata["gpu"] = torch.cuda.get_device_name(local_rank)
    metadata["cuda"] = torch.version.cuda

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    names = language_linear_names(model, torch)
    lora = LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
                      target_modules=names, bias="none")
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name or ".language_model.layers." not in name for name in trainable):
        raise RuntimeError("Unsafe trainable parameter set: expected language-layer LoRA weights only")
    metadata["target_module_count"] = len(names)
    metadata["trainable_parameter_count"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    metadata["checkpoint_reload_device"] = "cpu"
    metadata["dataloader_num_workers"] = 0
    write_manifest(args.output / "run_manifest.json", metadata)

    checkpoint_config = checkpoint_options(bool(dev_rows), args.eval_steps, args.checkpoint_selection)
    if fractions:
        if args.checkpoint_selection != "external":
            parser.error("Explicit milestone selection requires --checkpoint-selection external")
        checkpoint_config.update(eval_strategy="no", save_strategy="no", load_best_model_at_end=False)
    training_args = TrainingArguments(
        output_dir=str(args.output),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        logging_steps=10,
        **checkpoint_config,
        save_total_limit=args.save_total_limit or None,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    class EvaluateFinalStep(TrainerCallback):
        def __init__(self):
            self.remaining = list(fractions)

        def on_step_end(self, args, state, control, **kwargs):
            milestone = bool(self.remaining and (state.epoch or 0) >= self.remaining[0])
            while self.remaining and (state.epoch or 0) >= self.remaining[0]:
                self.remaining.pop(0)
            # Include the final step even when the run is shorter than eval_steps.
            if milestone or state.global_step >= state.max_steps:
                control.should_evaluate = bool(dev_rows)
                control.should_save = True
            return control

    class CPUCheckpointTrainer(Trainer):
        def _load_best_model(self):
            reload_lora_checkpoint(self.accelerator.unwrap_model(self.model), self.state.best_model_checkpoint)

    trainer = CPUCheckpointTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(tokenized),
        eval_dataset=Dataset.from_list(dev_tokenized) if dev_rows else None,
        callbacks=[EvaluateFinalStep()] if dev_rows or fractions else None,
        data_collator=lambda features: collate(features, tokenizer.pad_token_id, torch),
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if dev_rows:
        metadata["initial_dev_loss"] = trainer.evaluate()["eval_loss"]
        if not math.isfinite(metadata["initial_dev_loss"]):
            raise RuntimeError("Non-finite initial development loss")
        write_manifest(args.output / "run_manifest.json", metadata)
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    if dev_rows and args.checkpoint_selection == "dev-loss" and (not trainer.state.best_model_checkpoint or trainer.state.best_metric is None
                     or not math.isfinite(trainer.state.best_metric)):
        raise RuntimeError("No finite development score/checkpoint selected; refusing to export an unvalidated adapter")
    if not math.isfinite(result.metrics["train_loss"]):
        raise RuntimeError("Non-finite training loss; refusing to export adapter")
    nonzero_b = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if not torch.isfinite(parameter).all().item():
                raise RuntimeError(f"Non-finite adapter parameter: {name}")
            if "lora_B" in name:
                nonzero_b += torch.count_nonzero(parameter).item()
    if nonzero_b == 0:
        raise RuntimeError("LoRA B matrices did not change from zero initialization")
    metadata["nonzero_lora_b_parameters"] = nonzero_b
    trainer.save_model(str(args.output / "final_adapter"))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(args.output / "final_adapter"))
    trainer.save_state()
    # Rank zero must not mark a distributed run complete while another rank failed.
    trainer.accelerator.wait_for_everyone()
    metadata.update(status="completed", global_step=trainer.state.global_step,
                    elapsed_seconds=time.perf_counter() - started,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    metrics=result.metrics,
                    checkpoint_selection=("last; external transfer selection required" if args.checkpoint_selection == "external"
                                          else "lowest held-out SFT dev loss" if dev_rows else "last; no development selection"),
                    best_checkpoint=trainer.state.best_model_checkpoint,
                    best_metric=trainer.state.best_metric)
    write_manifest(args.output / "run_manifest.json", metadata)
    print(json.dumps({"status": "completed", "output": str(args.output), "global_step": trainer.state.global_step}))


if __name__ == "__main__":
    main()
