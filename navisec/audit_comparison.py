"""Describe paired evaluation changes without changing the frozen primary scores."""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from navisec.prepare_public import read_jsonl, sha256_file
from navisec.summarize_phase1 import paired_interval


PUBLIC_TASKS = {"cti_mcq", "cti_rcm", "seceval"}


def exact_paired_p(wins: int, losses: int) -> float:
    if wins < 0 or losses < 0:
        raise ValueError("Counts cannot be negative")
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def paired_audit(baseline: list[dict], tuned: list[dict]) -> dict:
    interval = paired_interval(baseline, tuned)
    right = {r["id"]: r for r in tuned}
    wins = losses = format_wins = cutoff_wins = 0
    for a in baseline:
        b = right[a["id"]]
        ac, bc = a["parsed"] == a["answer"], b["parsed"] == b["answer"]
        wins += int(bc and not ac)
        losses += int(ac and not bc)
        format_wins += int(bc and a["parsed"] is None and not a.get("truncated", False))
        cutoff_wins += int(bc and a.get("truncated", False))
    return {**interval, "wins": wins, "losses": losses,
            "exact_mcnemar_p": exact_paired_p(wins, losses),
            "wins_from_base_invalid_not_cutoff": format_wins,
            "wins_from_base_cutoff": cutoff_wins}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.run / f"{n}_eval/predictions.jsonl" for n in ("baseline", "sft")]
    rows = [read_jsonl(p) for p in paths]
    report = {
        "analysis": "post-hoc descriptive audit; primary answers and scores unchanged",
        "prediction_sha256": {n: sha256_file(p) for n, p in zip(("baseline", "sft"), paths)},
        "overall": paired_audit(*rows),
        "public_subset": paired_audit(*[[r for r in model if r["task"] in PUBLIC_TASKS] for model in rows]),
        "mean_output_tokens": {n: sum(r["generated_tokens"] for r in model) / len(model)
                               for n, model in zip(("baseline", "sft"), rows)},
        "limitations": ["inspected development set", "single training seed", "different GPU types",
                        "format and output-budget sensitivity", "not proof of generalization or overfitting"],
    }
    output = args.run / "audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
