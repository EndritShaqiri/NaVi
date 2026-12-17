"""Bounded, exact-answer GRPO continuation of the immutable Navi v3 SFT adapter."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

from navisec.choice_panel import write_json
from navisec.evaluate import adapter_fingerprint, completed_tokens
from navisec.generate_verified import write_jsonl
from navisec.grpo_data import validate
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.train_sft import BASE_MODEL, BASE_REVISION, environment_versions

SFT_SHA = "d9382cc9ddc80902506a65a9cc17e9319c901522937050f71bd870724a732d72"
TRL_VERSION = "1.17.1"
RATES = (5e-7, 1e-6)
MILESTONES = (25, 50, 100)


def exact_reward(text, answer, terminated):
    if answer not in ("A", "B", "C", "D"):
        raise ValueError("Invalid gold label")
    return float(terminated and isinstance(text, str) and text.strip() == answer)


def rollout_summary(rows):
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise ValueError("Audit requires exactly 200 unique training prompts")
    if any(len(r["samples"]) != 4 for r in rows):
        raise ValueError("Audit requires four samples per prompt")
    samples = [s for r in rows for s in r["samples"]]
    for row in rows:
        for s in row["samples"]:
            if s["reward"] != exact_reward(s["response"], row["answer"], not s["truncated"]):
                raise ValueError("Reward does not match raw response")
    mixed = sum(len({s["reward"] for s in r["samples"]}) > 1 for r in rows) / len(rows)
    invalid = sum(s["response"].strip() not in ("A", "B", "C", "D") for s in samples) / len(samples)
    truncated = sum(s["truncated"] for s in samples) / len(samples)
    return {"n": 200, "mixed_reward_fraction": mixed, "invalid_fraction": invalid,
            "truncated_fraction": truncated, "reward_mean": sum(s["reward"] for s in samples) / len(samples),
            "pass": mixed >= .10 and invalid <= .10 and truncated <= .05}


def config_kwargs(output, rate, steps):
    if rate not in RATES or steps not in (2, 100):
        raise ValueError("Outside bounded GRPO plan")
    return dict(output_dir=str(output), per_device_train_batch_size=1, gradient_accumulation_steps=16,
        max_steps=steps, learning_rate=rate, warmup_steps=5 if steps == 100 else 0,
        lr_scheduler_type="constant_with_warmup", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, num_generations=4,
        max_completion_length=32, temperature=1.0, top_p=1.0, top_k=0,
        beta=.04, disable_dropout=True, loss_type="dapo", scale_rewards="group",
        num_iterations=1, epsilon=.2, max_grad_norm=.5, mask_truncated_completions=True,
        chat_template_kwargs={"enable_thinking": False}, sync_ref_model=False,
        use_vllm=False, remove_unused_columns=False, report_to="none", push_to_hub=False,
        logging_steps=1, save_strategy="no", seed=42, data_seed=42,
        dataloader_num_workers=0, optim="adamw_torch", weight_decay=0.0)


def smoke_rows(rows, audit):
    mixed = {r["id"] for r in audit if len({s["reward"] for s in r["samples"]}) > 1}
    selected = [r for r in rows if r["id"] in mixed]
    if len(selected) < 8:
        raise ValueError("Not enough training-only mixed-reward prompts for the smoke test")
    return selected


def inputs(bundle, expected):
    if sha256_file(bundle / "manifest.json") != expected:
        raise ValueError("Frozen GRPO manifest changed")
    spec = json.loads((bundle / "manifest.json").read_text())
    if spec["format"] != "navi_grpo_frozen_v1":
        raise ValueError("Unknown data format")
    parts = {}
    for split in ("train", "dev"):
        if sha256_file(bundle / f"{split}.jsonl") != spec["parts"][split]["sha256"]:
            raise ValueError("Frozen GRPO split changed")
        parts[split] = validate(read_jsonl(bundle / f"{split}.jsonl"))
        if len(parts[split]) != spec["parts"][split]["n"] or any(r["assigned_split"] != split for r in parts[split]):
            raise ValueError("Split mismatch")
    if {g for r in parts["train"] for g in r["source_groups"]} & {g for r in parts["dev"] for g in r["source_groups"]}:
        raise ValueError("Train/dev group overlap")
    return spec, parts


def tensor_digest(model, name):
    from peft import get_peft_model_state_dict
    h = hashlib.sha256()
    for key, value in sorted(get_peft_model_state_dict(model, adapter_name=name).items()):
        h.update(key.encode())
        h.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def audit_rollouts(model, tokenizer, rows, output):
    import torch
    from transformers import set_seed
    set_seed(42)
    model.eval()
    results = []
    for row in rows[:200]:
        encoding = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True).to("cuda")
        with torch.inference_mode():
            generated = model.generate(**encoding, do_sample=True, temperature=1., top_p=1., top_k=0,
                max_new_tokens=32, num_return_sequences=4, use_cache=True,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        samples = []
        for seq in generated:
            ids, truncated = completed_tokens(seq[encoding["input_ids"].shape[-1]:].tolist(), [tokenizer.eos_token_id], 32)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            samples.append({"response": text, "truncated": truncated, "completion_ids": ids,
                            "reward": exact_reward(text, row["answer"], not truncated)})
        results.append({"id": row["id"], "answer": row["answer"], "topic": row["topic"], "samples": samples})
        if len(results) % 25 == 0:
            print(f"Rollout audit {len(results)}/200", flush=True)
    write_jsonl(output / "rollouts.jsonl", results)
    report = rollout_summary(results)
    write_json(output / "rollout_audit.json", {**report, "adapter_sha256": SFT_SHA,
               "rollouts_sha256": sha256_file(output / "rollouts.jsonl")})
    return report


def run(bundle, expected, adapter, output, rate, steps, mode, audit_dir):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback, set_seed
    from navisec.package_scc import verify_payload

    verify_payload(Path.cwd())
    spec, parts = inputs(bundle, expected)
    if adapter_fingerprint(adapter) != SFT_SHA:
        raise ValueError("Not the designated Navi v3 adapter")
    if output.exists():
        raise ValueError("Preserve existing run; use a versioned retry")
    if not (torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Requires one assigned SCC BF16 GPU")
    if mode == "train":
        config_kwargs(output, rate, steps)
        if importlib.metadata.version("trl") != TRL_VERSION:
            raise RuntimeError(f"GRPO implementation requires verified trl=={TRL_VERSION}")
        report = json.loads((audit_dir / "rollout_audit.json").read_text())
        raw = read_jsonl(audit_dir / "rollouts.jsonl")
        if (report["adapter_sha256"] != SFT_SHA or not rollout_summary(raw)["pass"]
                or sha256_file(audit_dir / "rollouts.jsonl") != report["rollouts_sha256"]
                or [r["id"] for r in raw] != [r["id"] for r in parts["train"][:200]]
                or [r["answer"] for r in raw] != [r["answer"] for r in parts["train"][:200]]):
            raise ValueError("No passing matching rollout audit")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for row in parts["train"]:
        ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if len(ids) > 1536:
            raise ValueError("Unexpected overlength prompt; no silent truncation")
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION,
        dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=(mode == "train"))
    output.mkdir(parents=True)
    metadata = {"status": "starting", "mode": mode, "initial_adapter_sha256": SFT_SHA,
        "training_manifest_sha256": expected, "job_id": os.environ.get("JOB_ID"),
        "gpu": torch.cuda.get_device_name(0), "versions": environment_versions(),
        "code_manifest_sha256": sha256_file(Path("payload_manifest.json"))}
    write_json(output / "run_manifest.json", metadata)
    if mode == "audit":
        audit = audit_rollouts(model, tokenizer, parts["train"], output)
        write_json(output / "run_manifest.json", {**metadata, "status": "completed", "audit_pass": audit["pass"]})
        if not audit["pass"]:
            raise RuntimeError("Insufficient reward diversity or invalid/truncated rollout rate")
        return
    from trl import GRPOConfig, GRPOTrainer

    def exact_answer(completion_ids, answer, **kwargs):
        return [exact_reward(tokenizer.decode(ids, skip_special_tokens=True), gold,
                             bool(ids) and ids[-1] == tokenizer.eos_token_id)
                for ids, gold in zip(completion_ids, answer, strict=True)]

    # A two-update plumbing test should not randomly choose only zero-advantage groups.
    selected_rows = smoke_rows(parts["train"], raw) if steps == 2 else parts["train"]
    train = Dataset.from_list([{"prompt": r["prompt"], "answer": r["answer"], "id": r["id"]} for r in selected_rows])
    initial = tensor_digest(model, "default")
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=exact_answer,
        args=GRPOConfig(**config_kwargs(output, rate, steps)), train_dataset=train)
    if "ref" not in model.peft_config or tensor_digest(model, "ref") != initial:
        raise RuntimeError("GRPO reference is not an exact frozen Navi v3 copy")
    model.set_adapter("default")
    for name, param in model.named_parameters():
        if ".ref." in name:
            param.requires_grad_(False)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".default." not in n or "lora_" not in n or ".language_model.layers." not in n for n, _ in trainable):
        raise RuntimeError("Only the policy language-layer LoRA may train")

    class Guard(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            gradients = [p.grad for _, p in trainable if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
                raise RuntimeError("Missing or nonfinite GRPO gradient")

        def on_log(self, args, state, control, logs=None, **kwargs):
            for k, v in (logs or {}).items():
                if isinstance(v, (int, float)) and not math.isfinite(v):
                    raise RuntimeError(f"Nonfinite training metric: {k}")
            if (logs or {}).get("kl", 0.) > .20:
                raise RuntimeError("KL exceeded the bounded pilot threshold")

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in MILESTONES or state.global_step == steps:
                if tensor_digest(model, "ref") != initial:
                    raise RuntimeError("Frozen reference weights changed")
                checkpoint = output / f"checkpoint-{state.global_step}"
                model.save_pretrained(checkpoint, selected_adapters=["default"])
                tokenizer.save_pretrained(checkpoint)
            return control

    trainer.add_callback(Guard())
    metadata.update(config=config_kwargs(output, rate, steps), trl=TRL_VERSION,
                    initial_tensor_sha256=initial, reference_tensor_sha256=initial,
                    training_ids=[r["id"] for r in selected_rows],
                    smoke_sampling="audit mixed-reward training prompts only" if steps == 2 else None)
    write_json(output / "run_manifest.json", metadata)
    result = trainer.train()
    trainer.save_state()
    final = tensor_digest(model, "default")
    if (not math.isfinite(result.metrics["train_loss"]) or final == initial
            or tensor_digest(model, "ref") != initial or adapter_fingerprint(adapter) != SFT_SHA
            or any(not torch.isfinite(p).all().item() for _, p in trainable)):
        raise RuntimeError("Post-training policy/reference integrity failure")
    write_json(output / "run_manifest.json", {**metadata, "status": "completed", "metrics": result.metrics,
        "global_step": trainer.state.global_step, "final_tensor_sha256": final,
        "reference_unchanged": True, "policy_changed": True,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "train"))
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit-dir", type=Path)
    p.add_argument("--learning-rate", type=float, default=5e-7)
    p.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    run(a.bundle, a.manifest_sha256, a.adapter, a.output, a.learning_rate, a.steps, a.mode, a.audit_dir)


if __name__ == "__main__":
    main()
