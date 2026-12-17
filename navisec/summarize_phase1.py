"""Build preliminary comparison tables only from completed, compatible runs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from navisec.prepare_public import read_jsonl


def paired_interval(baseline: list[dict], tuned: list[dict], repetitions: int = 2000) -> dict:
    left = {row["id"]: row for row in baseline}
    right = {row["id"]: row for row in tuned}
    if not left or left.keys() != right.keys() or len(left) != len(baseline) or len(right) != len(tuned):
        raise ValueError("Paired comparison requires matching, unique, nonempty IDs")
    differences = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if (a["task"], a["answer"], a["prompt"]) != (b["task"], b["answer"], b["prompt"]):
            raise ValueError("Paired examples have different tasks, prompts, or answer keys")
        differences.append(int(b["parsed"] == b["answer"]) - int(a["parsed"] == a["answer"]))
    rng = random.Random(42)
    samples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(repetitions))
    return {"n": len(differences), "difference": sum(differences) / len(differences),
            "ci95": [samples[int(repetitions * 0.025)], samples[int(repetitions * 0.975)]],
            "bootstrap_unit": "question", "bootstrap_samples": repetitions, "seed": 42}


def summarize(run: Path) -> dict:
    results = {}
    for name in ("baseline", "sft"):
        path = run / f"{name}_eval/summary.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") == "completed":
                results[name] = result
    comparison = {}
    if len(results) == 2:
        for key in ("input_sha256", "model", "revision", "precision", "thinking", "max_new_tokens", "limit", "parser_version",
                    "do_sample", "batch_size", "generation_version"):
            if results["baseline"].get(key) != results["sft"].get(key):
                raise ValueError(f"Incompatible evaluation protocols: {key}")
        a = read_jsonl(run / "baseline_eval/predictions.jsonl")
        b = read_jsonl(run / "sft_eval/predictions.jsonl")
        if {row["task"] for row in a} != {row["task"] for row in b}:
            raise ValueError("Evaluation task sets differ")
        for task in sorted({row["task"] for row in a}):
            comparison[task] = paired_interval([row for row in a if row["task"] == task],
                                               [row for row in b if row["task"] == task])
    lines = ["# Phase 1 Preliminary Results", "", "Only completed runs appear below. Missing results are pending, not zero.", "",
             "| Task | Baseline | SFT | Difference (95% paired bootstrap CI) |",
             "|---|---:|---:|---|" ]
    tasks = sorted({task for result in results.values() for task in result["tasks"]})
    for task in tasks:
        cells = [f"{100 * results[name]['tasks'][task]['accuracy']:.1f}%" if name in results and task in results[name]["tasks"]
                 else "pending" for name in ("baseline", "sft")]
        difference = comparison.get(task)
        delta = (f"{100 * difference['difference']:+.1f} pp [{100 * difference['ci95'][0]:+.1f}, {100 * difference['ci95'][1]:+.1f}]"
                 if difference else "pending")
        lines.append(f"| {task} | {cells[0]} | {cells[1]} | {delta} |")
    if not tasks:
        lines.append("| All model experiments | pending | pending | pending |")
    lines += ["", "Invalid answers count as wrong; they are not discarded.", "",
              "| Task | Baseline invalid / truncated | SFT invalid / truncated |", "|---|---:|---:|"]
    for task in tasks:
        cells = []
        for name in ("baseline", "sft"):
            stats = results.get(name, {}).get("tasks", {}).get(task)
            cells.append(f"{stats['invalid']} / {stats.get('truncated', 0)} of {stats['n']}" if stats else "pending")
        lines.append(f"| {task} | {cells[0]} | {cells[1]} |")
    lines += ["", "These are public benchmark and development diagnostics, not final held-out evidence.",
              "A shared-data run does not isolate the effect of the missing identity slice.",
              "Policy cases are single decisions, not counterfactual pairs. Final-epoch selection is fixed.",
              "", "## Remaining Work", "", "Complete reviewed identity/control data, matched SFT control, identity transfer and IFEval diagnostics.",
              "Defer GRPO and seed replication until after the midway report."]
    run.mkdir(parents=True, exist_ok=True)
    (run / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = {"completed_runs": list(results), "comparisons": comparison, "results": results}
    (run / "comparison.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))


if __name__ == "__main__":
    main()
