"""Prepare source-extractive cyber SFT and explanatory general replay, without final labels."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from navisec.choice_panel import prompt_for, write_json
from navisec.generate_verified import write_jsonl
from navisec.knowledge_full import SPEC
from navisec.knowledge_pilot import document
from navisec.prepare_public import digest, read_jsonl, sha256_file, smoltalk_rows
from navisec.prepare_redsage import OverlapIndex, SourceGroups, source_keys, iter_source
from navisec.tokenize import tokenize_row
from navisec.train_sft import BASE_MODEL, BASE_REVISION, validate_training_rows, validate_sft_splits

SEED = "navi-v3-source-explanations-20261208-v1"
BAD = re.compile(r"<\||</?think>|ctibench|seceval|mmlu|```|\b(?:deprecated|deprecation|revoked)\b", re.I)
NOISE = re.compile(r"\b(?:subscribe|cookies|privacy policy|copyright|all rights reserved|edit this|sign up|"
                   r"citation needed|learn more|read more|see also|references|external links|navigation|"
                   r"this article needs|this section needs|retrieved on|last modified)\b", re.I)
CYBER = re.compile(r"\b(?:security|cyber\w*|malware|ransomware|phishing|cryptograph\w*|authentication|"
                   r"authorization|vulnerabilit\w*|encryption|firewall|intrusion|forensic\w*|"
                   r"threat|access control|denial.of.service|data breach|computer virus|network attack)\b", re.I)
FRAMEWORKS = {"Technique", "Tactic", "Mitigation", "CWE", "CAPEC", "Data Source", "owasp_topten", "cheatsheet"}
SHARES = {"cybersecurity": .5, "general_reasoning": .4, "general_instruction": .1}


def order(text):
    return digest(SEED + ":" + text)


def clean(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\\([\W_])", r"\1", text)
    text = re.sub(r"\[\s*\d+(?:,\s*\d+)*\s*\]", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", html.unescape(text).replace("**", "").replace("__", "")).strip()


def abstract(seed):
    if BAD.search(seed[:5000]):
        return None
    selected = []
    for block in re.split(r"\n\s*\n", seed[:18000]):
        if block.lstrip().startswith(("#", "|", "* ", "- ")) or "|" in block or NOISE.search(block):
            continue
        text = clean(block)
        words = text.split()
        if not 25 <= len(words) <= 140 or not text.endswith((".", "!", "?")):
            continue
        if BAD.search(text) or "http" in text or re.search(r"\b(?:above|below|preceding|following table)\b", text, re.I):
            continue
        selected.append(text)
        if sum(len(t.split()) for t in selected) >= 65:
            break
    text = "\n\n".join(selected)
    return text if 45 <= len(text.split()) <= 240 else None


def source_documents(raw):
    seed = raw.get("seed_data") or ""
    urls = re.findall(r"https?://[^\s)\]>\"]+", seed)
    urls += ["https://attack.mitre.org" + p for p in re.findall(r"\]\((/(?:techniques|tactics|mitigations|datasources)/[^)\s]+)", seed)]
    if raw.get("type") == "wikipedia":
        urls.append("https://en.wikipedia.org/wiki/" + raw["title"].replace(" ", "_"))
    return {document(u) for u in urls}


def make(key, group, user, answer, topic, source, revision, license_name, status, **extra):
    return {"id": "v3:" + digest(key)[:24], "split_group": group, "topic": topic,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            "source_id": source, "source_version": revision, "license": license_name,
            "validation_status": status, **extra}


def cyber_candidates(root, blocked_docs, audit):
    manifest = json.loads((root / "source_manifest.json").read_text())
    files = sorted(root.glob("cybersecurity_knowledge*/*.parquet"))
    groups = SourceGroups()
    for p in files:
        if sha256_file(p) != manifest["files"][p.relative_to(root).as_posix()]:
            raise ValueError("RedSage source fingerprint mismatch")
    for raw, _ in iter_source(files, root):
        groups.add(source_keys(raw))
    unique = {}
    for raw, category in iter_source(files, root):
        title = raw.get("title", "").strip()
        kind = raw.get("type")
        seed = raw.get("seed_data") or ""
        if not title or kind not in FRAMEWORKS | {"wikipedia", "cybersecurity_roadmap"}:
            continue
        if kind not in FRAMEWORKS and not CYBER.search(title + " " + seed[:2500]):
            continue
        group = groups.root(source_keys(raw)[0])
        if group in unique:
            continue
        try:
            docs_for_row = source_documents(raw)
        except ValueError:
            audit["cyber_malformed_source_url"] += 1
            continue
        if docs_for_row & blocked_docs:
            audit["cyber_protected_source_document"] += 1
            continue
        text = abstract(seed)
        if not text:
            audit["cyber_no_clean_source_abstract"] += 1
            continue
        unique[group] = {"title": clean(title), "evidence": text, "kind": kind, "category": category,
                         "group": "redsage-source:" + digest(group), "original_id": raw["id"]}
    docs = sorted(unique.values(), key=lambda r: order(r["group"]))
    audit["cyber_unique_source_documents"] = len(docs)
    for pos, d in enumerate(docs):
        title, evidence, group = d["title"], d["evidence"], d["group"]
        common = dict(source="RISys-Lab/RedSage-Conv source text", revision=manifest["revision"],
                      license_name="Gated RedSage terms; underlying source licenses retained by their owners",
                      status="source_verified", source_title=title, source_kind=d["kind"],
                      evidence=evidence, evidence_sha256=digest(evidence),
                      validation_method="Verbatim cleaned source excerpt, not synthetic RedSage answer; source accuracy not independently certified")
        yield make(group + ":explain", group, f"Explain {title} in a cybersecurity context.", evidence,
                   "cybersecurity", response_type="source_explanation", **common)
        # Exact excerpt attribution, not an invented scenario or mitigation judgment.
        peers = [p for p in docs if p["kind"] == d["kind"] and p["group"] != group
                 and p["title"].casefold() not in evidence.casefold() and p["title"].casefold() != title.casefold()]
        peers = sorted(peers, key=lambda p: order(group + p["group"]))
        distractors = list(dict.fromkeys(p["title"] for p in peers))[:3]
        if len(distractors) != 3:
            continue
        answer_index = pos % 4
        choices = distractors[:]
        choices.insert(answer_index, title)
        item = {"question_text": "Which cybersecurity entry is described by this excerpt?\n\n" + evidence,
                "choices": choices}
        # Keep short-answer adherence represented without dominating supervised tokens.
        letter = "ABCD"[answer_index]
        if pos % 4 == 0:
            prompt, target = prompt_for(item), letter
        else:
            prompt = "Choose the single best answer. Start with its letter, then give a short explanation.\n\n" + item["question_text"]
            prompt += "\n\n" + "\n".join(f"{a}. {b}" for a, b in zip("ABCD", choices))
            target = f"{letter}. {title}\n\n" + evidence
        yield make(group + ":mcq", group, prompt, target, "cybersecurity",
                   response_type="source_attribution_mcq", **common)


def sciq_candidates(path):
    import pyarrow.parquet as pq
    if sha256_file(path) != SPEC["sciq_train"][1]:
        raise ValueError("SciQ fingerprint mismatch")
    for i, raw in enumerate(pq.read_table(path).to_pylist()):
        evidence = raw["support"].strip()
        if not 35 <= len(evidence.split()) <= 210 or BAD.search(evidence):
            continue
        if re.search(r"\b(?:figure|diagram|table|above|below|following questions)\b", evidence, re.I):
            continue
        choices = [raw["correct_answer"], *(raw[f"distractor{x}"] for x in (1, 2, 3))]
        if len({clean(x).casefold() for x in choices}) != 4 or any(not x.strip() for x in choices):
            continue
        correct = choices.pop(0)
        choices.insert(i % 4, correct)
        letter = "ABCD"[i % 4]
        question = raw["question"].strip()
        if i % 5 == 0:
            prompt = prompt_for({"question_text": question, "choices": choices})
            answer = letter
        elif i % 5 == 1:
            prompt, answer = question, correct + ".\n\n" + evidence
        else:
            prompt = "Answer with the correct letter first, then explain briefly.\n\n" + question + "\n\n"
            prompt += "\n".join(f"{a}. {b}" for a, b in zip("ABCD", choices))
            answer = letter + ". " + correct + "\n\n" + evidence
        yield make(f"sciq:{i}", "sciq-source:" + digest(clean(evidence).casefold()), prompt, answer,
                   "general_reasoning", "allenai/sciq train", SPEC["sciq_train"][2].split("/")[-1],
                   "CC-BY-NC-3.0; noncommercial research only", "source_verified", evidence=evidence,
                   validation_method="Dataset gold label and provided support paragraph; no generated rationale")


def candidate_build(root, output):
    if output.exists():
        raise ValueError("Candidate output already exists")
    cti_path = root / "data/eval_raw/cti-mcq.tsv"
    with cti_path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f, delimiter="\t"))
    protected = [{"id": f"protected-cti:{i}", "question_text": r["Question"]} for i, r in enumerate(raw)]
    blocked_docs = {document(r["URL"]) for r in raw}
    tiny = json.loads((root / "data/v3/baseline_seed_v1/tiny_stems.json").read_text())["stems"]
    protected += [{"id": f"protected-tiny:{i}", "question_text": q} for i, q in enumerate(tiny)]
    index = OverlapIndex(protected, .45)
    audit = Counter()
    from navisec.v3_sources import official_candidates, ATTACK_HASH, ATTACK_REVISION, CWE_HASH
    candidates = list(official_candidates(root, blocked_docs, audit))
    candidates.extend(sciq_candidates(root / "tmp/knowledge_full_sciq_train.parquet"))
    smol_path = root / "data/raw/smoltalk2_magpie_0.parquet"
    smol_spec = json.loads((root / "data/curated/manifest.json").read_text())["sources"]["smoltalk2_magpie_shard0"]
    if sha256_file(smol_path) != smol_spec["sha256"]:
        raise ValueError("SmolTalk fingerprint mismatch")
    for r in smoltalk_rows(smol_path, smol_spec["revision"]):
        user, answer = (m["content"] for m in r["messages"])
        if not 35 <= len(answer.split()) <= 240 or len(user.split()) > 400 or BAD.search(user + answer):
            continue
        r["topic"] = ("general_reasoning" if re.search(r"\b(?:why|explain|calculate|solve|compare|difference|how does|what is|what are)\b", user, re.I)
                      else "general_instruction")
        r["source_id"] = "HuggingFaceTB/smoltalk2 magpie-ultra no-thinking"
        r["validation_method"] = "Original synthetic answer; format filtered, not fact checked"
        candidates.append(r)
    output.mkdir(parents=True)
    seen, result = set(), []
    for r in sorted(candidates, key=lambda r: order(r["id"])):
        text = r["messages"][0]["content"]
        key = clean(text).casefold()
        if key in seen:
            audit["duplicate_prompt"] += 1
            continue
        if any(index.matches(m["content"]) for m in r["messages"]):
            audit["protected_benchmark_overlap"] += 1
            continue
        seen.add(key)
        r["assigned_split"] = "dev" if int(order("split:" + r["split_group"])[:8], 16) % 20 == 0 else "train"
        result.append(r)
    validate_training_rows(result, len(result))
    write_jsonl(output / "candidates.jsonl", result)
    write_jsonl(output / "protected_stems.jsonl", protected)
    manifest = {"format": "navi_v3_candidates_v1", "seed": SEED, "audit": dict(audit),
                "counts": dict(Counter(r["topic"] for r in result)), "candidate_sha256": sha256_file(output / "candidates.jsonl"),
                "protected_sha256": sha256_file(output / "protected_stems.jsonl"),
                "raw_cti_sha256": sha256_file(cti_path), "smoltalk": smol_spec,
                "official_sources": {"attack_revision": ATTACK_REVISION, "attack_sha256": ATTACK_HASH,
                                     "cwe_version": "5.0", "cwe_sha256": CWE_HASH},
                "source_policy": "No benchmark labels; cyber answers extracted from official ATT&CK/CWE records; no RedSage source or synthetic answers",
                "license_restriction": "Research-only candidate: includes CC-BY-NC SciQ; preserve MITRE and SmolTalk attribution"}
    write_json(output / "candidate_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def take_tokens(rows, targets):
    result, totals = [], Counter()
    for row in sorted(rows, key=lambda r: order("select:" + r["id"])):
        topic = row["topic"]
        if totals[topic] < targets[topic]:
            result.append(row)
            totals[topic] += row["assistant_token_count"]
    if any(totals[k] < v for k, v in targets.items()):
        raise ValueError(f"Insufficient token budget: {dict(totals)} / {targets}")
    return result, dict(totals)


def freeze(bundle, baseline, output, expected_baseline):
    from transformers import AutoTokenizer
    if output.exists():
        raise ValueError("Frozen training output already exists")
    if sha256_file(baseline / "frozen/plan.json") != expected_baseline:
        raise ValueError("Baseline plan fingerprint mismatch")
    plan = json.loads((baseline / "frozen/plan.json").read_text())
    if sha256_file(baseline / "frozen/questions.jsonl") != plan["questions_sha256"]:
        raise ValueError("Baseline questions changed")
    spec = json.loads((bundle / "candidate_manifest.json").read_text())
    for name, field in (("candidates.jsonl", "candidate_sha256"), ("protected_stems.jsonl", "protected_sha256")):
        if sha256_file(bundle / name) != spec[field]:
            raise ValueError("Candidate bundle changed")
    protected = read_jsonl(bundle / "protected_stems.jsonl") + read_jsonl(baseline / "frozen/questions.jsonl")
    index = OverlapIndex(protected, .45)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    pools, rejected = defaultdict(list), Counter()
    for row in read_jsonl(bundle / "candidates.jsonl"):
        if any(index.matches(m["content"]) for m in row["messages"]):
            rejected["protected_overlap"] += 1
            continue
        try:
            enc = tokenize_row(tokenizer, row, 2048, "final-response-v1")
        except ValueError as e:
            rejected[str(e).split(":")[0].split(" v3")[0]] += 1
            continue
        row["token_count"] = len(enc["input_ids"])
        row["assistant_token_count"] = sum(x != -100 for x in enc["labels"])
        pools[row["assigned_split"]].append(row)
    available = Counter()
    for row in pools["train"]:
        available[row["topic"]] += row["assistant_token_count"]
    total_budget = int(min(available[t] / share for t, share in SHARES.items()))
    total_budget = min(2_000_000, total_budget)
    if total_budget < 300_000:
        raise ValueError(f"Too little screened supervision: {dict(available)}")
    train, tokens = take_tokens(pools["train"], {k: int(total_budget * v) for k, v in SHARES.items()})
    # A small source-disjoint loss diagnostic; transfer data never feeds Trainer.
    dev, dev_tokens = take_tokens(pools["dev"], {k: int(12_000 * v) for k, v in SHARES.items()})
    validate_training_rows(train, len(train))
    validate_training_rows(dev, len(dev))
    validate_sft_splits(train, dev)
    output.mkdir(parents=True)
    for name, rows in (("train", train), ("dev", dev)):
        write_jsonl(output / f"{name}.jsonl", rows)
    manifest = {"format": "navi_v3_sft_v1", "seed": SEED, "model": BASE_MODEL, "revision": BASE_REVISION,
                "baseline_plan_sha256": expected_baseline, "candidate_manifest_sha256": sha256_file(bundle / "candidate_manifest.json"),
                "max_length": 2048, "loss_mode": "final-response-v1", "rejected": dict(rejected),
                "available_train_tokens": dict(available), "train_tokens_by_topic": tokens, "dev_tokens_by_topic": dev_tokens,
                "train": {"n": len(train), "sha256": sha256_file(output / "train.jsonl")},
                "dev": {"n": len(dev), "sha256": sha256_file(output / "dev.jsonl")},
                "train_source_groups": len({r["split_group"] for r in train}),
                "response_types": dict(Counter(r.get("response_type", r["source_id"]) for r in train)),
                "limitation": "Lexical/source screening cannot prove semantic or pretraining independence; source extraction is not an expert correctness audit",
                "license_restriction": spec["license_restriction"]}
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    print("TRAINING_MANIFEST_SHA256=" + sha256_file(output / "manifest.json"), flush=True)


def package(root, bundle, output):
    files = {p.relative_to(root).as_posix(): p for folder, glob in (("navisec", "*.py"), ("tests", "test_*.py"), ("scripts", "scc_v3*.sh"))
             for p in (root / folder).glob(glob)}
    for p in bundle.glob("*.json*"):
        files["bundle/" + p.name] = p
    files["pyproject.toml"] = root / "pyproject.toml"
    for source, dest in (("tmp/v3_attack_LICENSE.txt", "provenance/ATTACK_LICENSE.txt"),
                         ("tmp/v3_cwe_terms.html", "provenance/CWE_TERMS.html")):
        files[dest] = root / source
    manifest = {"format": "navi_scc_payload_v1", "files": {n: sha256_file(p) for n, p in sorted(files.items())}}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name, p in files.items():
            z.write(p, name)
        z.writestr("payload_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"archive": str(output), "sha256": sha256_file(output), "bytes": output.stat().st_size}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("candidates", "freeze", "package"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--bundle", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--baseline-sha256")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "candidates":
        candidate_build(args.root, args.output)
    elif args.mode == "freeze":
        freeze(args.bundle, args.baseline, args.output, args.baseline_sha256)
    else:
        package(args.root, args.bundle, args.output)


if __name__ == "__main__":
    main()
