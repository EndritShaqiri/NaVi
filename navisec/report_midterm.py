"""Render report tables only from a complete, verified matched midway run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from navisec.evaluate import parse_completed_answer, score
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.summarize_phase1 import summarize
from navisec.train_sft import BASE_MODEL, BASE_REVISION
from navisec.audit_comparison import paired_audit, PUBLIC_TASKS


def render_tables(run: Path, output: Path, dataset: Path) -> None:
    expected = read_jsonl(dataset)
    if len(expected) != 100 or sha256_file(dataset) != "d8b489544f4a6407bf3d62302037169a8bf07cb57e2340fdbdecfb5042dd92b3":
        raise ValueError("Midway report requires the frozen 100-item diagnostic")
    for name in ("baseline", "sft"):
        summary = json.loads((run / f"{name}_eval/summary.json").read_text())
        config = {"status": "completed", "n": 100, "thinking": False, "do_sample": False,
                  "model": BASE_MODEL, "revision": BASE_REVISION,
                  "batch_size": 1, "max_new_tokens": 2048, "limit": None,
                  "input_sha256": sha256_file(dataset)}
        if any(summary.get(k) != v for k, v in config.items()):
            raise ValueError(f"Unexpected report protocol: {name}")
        rows = read_jsonl(run / f"{name}_eval/predictions.jsonl")
        if len(rows) != len(expected) or any(any(row.get(k) != v for k, v in item.items())
                                             for row, item in zip(rows, expected)):
            raise ValueError("Predictions differ from the frozen questions")
        for row in rows:
            parsed = parse_completed_answer(row["task"], row["generated"], truncated=row["truncated"], thinking=False)
            if parsed != row["parsed"]:
                raise ValueError("Saved answer differs from strict re-parsing")
        if score(rows) != summary["tasks"] or sorted(t["n"] for t in summary["tasks"].values()) != [20] * 5:
            raise ValueError("Saved scores differ from recomputed scores")
    data = summarize(run)
    results = data["results"]
    if results["baseline"].get("adapter_sha256") is not None or not results["sft"].get("adapter_sha256"):
        raise ValueError("Expected an unadapted baseline and a fingerprinted adapter")
    labels = {"cti_mcq": "Knowledge", "cti_rcm": "Error type", "seceval": "Security Q\&A",
              "identity_policy": "Access rules", "cvss31": "Severity score"}
    rows = [read_jsonl(run / f"{n}_eval/predictions.jsonl") for n in ("baseline", "sft")]
    overall_audit = paired_audit(*rows)
    public_audit = paired_audit(*[[r for r in model if r["task"] in PUBLIC_TASKS] for model in rows])
    overall = {name: sum(t['correct'] for t in result['tasks'].values()) for name, result in results.items()}
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\begin{tabular}{lrrlrr}", r"\toprule",
             r"Task & Qwen (\%) & SFT (\%) & Change, points & Qwen I (T) & SFT I (T) \\", r"\midrule"]
    d = overall_audit
    lines += [f"Overall (100) & {overall['baseline']:.1f} & {overall['sft']:.1f} & "
              f"{100*d['difference']:+.1f} & "
              f"{sum(t['invalid'] for t in results['baseline']['tasks'].values())} "
              f"({sum(t['truncated'] for t in results['baseline']['tasks'].values())}) & "
              f"{sum(t['invalid'] for t in results['sft']['tasks'].values())} "
              f"({sum(t['truncated'] for t in results['sft']['tasks'].values())}) " + r"\\", r"\midrule"]
    for task, label in labels.items():
        a, b = (results[name]["tasks"][task] for name in ("baseline", "sft"))
        d = data["comparisons"][task]
        lines.append(f"{label} & {100*a['accuracy']:.1f} & {100*b['accuracy']:.1f} & "
                     f"{100*d['difference']:+.1f} & "
                     f"{a['invalid']} ({a['truncated']}) & {b['invalid']} ({b['truncated']}) " + r"\\")
    lines += [r"\midrule", f"Public subset & {100*results['baseline']['public_macro_accuracy']:.1f} & "
              f"{100*results['sft']['public_macro_accuracy']:.1f} & --- & --- & --- " + r"\\",
              r"\bottomrule", r"\end{tabular}",
              r"\caption{Paired development comparison: 20 questions per task, 100 total. I = invalid answers; T = answers cut off at the output limit (a subset of I). All invalid answers count as wrong. The public subset is Knowledge, Error type, and Security Q\&A (60 questions), not the overall score. These observed differences do not establish general improvement.}",
              r"\label{tab:results}", r"\end{table*}", "",
              r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrrr}", r"\toprule",
              r"Questions & Wins & Losses & Exact $p$ \\", r"\midrule",
              f"All 100 & {overall_audit['wins']} & {overall_audit['losses']} & {overall_audit['exact_mcnemar_p']:.4f} " + r"\\",
              f"Public 60 & {public_audit['wins']} & {public_audit['losses']} & {public_audit['exact_mcnemar_p']:.4f} " + r"\\",
              r"\bottomrule", r"\end{tabular}",
              r"\caption{Exploratory exact paired tests (McNemar). A win means only the adapter is correct; a loss means only Qwen is correct. Neither $p$-value is below 0.05. These checks were added after inspecting results and are not a preregistered confirmatory analysis.}",
              r"\label{tab:audit}", r"\end{table}", "",
              r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrr}", r"\toprule",
              r"Measurement & Qwen & SFT \\", r"\midrule"]
    a, b = results["baseline"], results["sft"]
    lines += [f"Generation seconds & {a['generation_seconds']:.0f} & {b['generation_seconds']:.0f} " + r"\\",
              f"Peak allocated GiB & {a['peak_allocated_gib']:.2f} & {b['peak_allocated_gib']:.2f} " + r"\\",
              f"Invalid / 100 & {sum(t['invalid'] for t in a['tasks'].values())} & {sum(t['invalid'] for t in b['tasks'].values())} " + r"\\",
              f"Cut off / 100 & {sum(t['truncated'] for t in a['tasks'].values())} & {sum(t['truncated'] for t in b['tasks'].values())} " + r"\\",
              f"Mean output tokens & {sum(r['generated_tokens'] for r in rows[0])/100:.0f} & {sum(r['generated_tokens'] for r in rows[1])/100:.0f} " + r"\\",
              r"\bottomrule", r"\end{tabular}",
              r"\caption{Output behavior and resource measurements. Qwen ran on H200 NVL; the adapter ran on RTX PRO 6000 Blackwell. Times exclude loading and queue wait. Hardware and output lengths differ, so this is not a controlled speed comparison.}",
              r"\label{tab:runtime}", r"\end{table}"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "verified", "output": str(output), "gpus": {n: r["gpu"] for n, r in results.items()}}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/midterm_results.tex"))
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/phase1_quick_diagnostics.jsonl"))
    args = parser.parse_args()
    render_tables(args.run, args.output, args.dataset)


if __name__ == "__main__":
    main()
