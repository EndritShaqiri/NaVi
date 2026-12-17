"""Build and lock a source-grounded, defensive MCQ fine-tuning corpus."""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from navisec.choice_panel import LETTERS, write_json
from navisec.choice_panel_data import word_key
from navisec.generate_verified import write_jsonl
from navisec.knowledge_pilot import (
    ARC_REPO, ARC_REVISION, EXPECTED_HASHES, document, option_key, order,
    read_arc, read_audit_inputs, read_defensive, score_development,
)
from navisec.prepare_public import read_jsonl, sha256_file
from navisec.prepare_redsage import OverlapIndex
from navisec.train_sft import BASE_MODEL, BASE_REVISION, validate_sft_splits, validate_training_rows


SPEC = {
    "nist53": ("source", "01f37cf90ea99d92242c936cbfbdebcc338eef1f71454e2acac36cc56e9bc062",
               "https://github.com/usnistgov/oscal-content/tree/v1.5.0/nist.gov/SP800-53/rev5"),
    "nist218": ("source", "b01634a5fdb382e7a12660c379a4d0bc3a2b8e29abccf2861834880005137117",
                "https://github.com/usnistgov/oscal-content/tree/v1.5.0/nist.gov/SP800-218/ver1"),
    "asvs": ("source", "98c8fe911b9edb403af8ee05d3ce8201ecac2659e313b053890a62847cdcf680",
             "https://github.com/OWASP/ASVS/tree/v5.0.0"),
    "d3csv": ("source", "979c5b82324893dd3f3c6bb2acbcd6b2a14b49566cbfb2052564665de13506c6",
              "https://d3fend.mitre.org/ontologies/d3fend/1.6.0/d3fend.csv"),
    "ocsf": ("zip", "0941e9d8cca35d75b47eac0a7a417fe9d0ff8c617104b7311a5ee73288771afb",
             "https://github.com/ocsf/ocsf-schema/blob/1.7.0/dictionary.json"),
    "cs_train": ("parquet", "b0449767ed986bfc2ca52b1244a46ef12f732756727f3cb0a4ab69ac8b3d282b",
                 "https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155"),
    "cs_val": ("parquet", "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660",
               "https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155"),
    "sciq_train": ("parquet", "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167",
                   "https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815"),
    "sciq_val": ("parquet", "455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a",
                 "https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815"),
    "openstax": ("json", "05f3a5228c4410ae966a5495ee849cc183ea42eddb8ecd1402af44356b557c6b",
                 "https://huggingface.co/datasets/upb-nlp/EduMUSE/tree/409d38da58fe91f7474be514b4c66cc8b0f9ceb7"),
}
REJECT_PROSE = re.compile(
    r"\b(?:exploit(?:s|ed|ing|ation|able)?|payloads?|shellcode|evad\w*|bypass\w*|exfiltrat\w*|"
    r"red.team\w*|penetration tests?|offensive|adversary emulation|weaponiz\w*)\b|"
    r"```|<\||\{\{|\}\}|\b(?:curl|wget|nmap|msfconsole|sqlmap)\s+-", re.I,
)
DEPENDENT = re.compile(
    r"\b(?:figure|diagram|table|graph|illustration|above|below|following exercises|previous exercise|"
    r"refer to|all of the above|both [a-d] and [a-d]|none of the above)\b", re.I,
)
OPENSTAX_BOOKS = (
    "business-ethics", "principles-financial-accounting", "principles-finance",
    "principles-economics-3e", "principles-microeconomics-3e", "principles-macroeconomics-3e",
    "introduction-philosophy", "us-history", "world-history-volume-1", "world-history-volume-2",
    "american-government-3e", "introduction-political-science", "introduction-anthropology",
    "psychology-2e", "lifespan-development", "introduction-sociology-3e",
    "principles-marketing", "introductory-statistics-2e", "introductory-business-statistics-2e",
)
OPTIONS_LINE = re.compile(r"^\s*([A-D])[.)]\s+", re.MULTILINE)
TARGETS = {"train": {"defensive": 2450, "general": 2500}, "dev": {"defensive": 100, "general": 100}}
ORDER_DEPENDENT = re.compile(
    r"\b(?:all of the above|none of the above|both [a-e] and [a-e]|[a-e] and [a-e] only|"
    r"options? [a-e] and [a-e]|answers? [a-e] and [a-e])\b", re.I
)


def json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(s: str) -> str:
    return " ".join(s.replace("\ufffd", "'").split()).strip()


def safe_piece(s: str, minimum=5, maximum=42) -> bool:
    return minimum <= len(word_key(s).split()) <= maximum and not REJECT_PROSE.search(s)


def row(key, source, group, stem, choices, correct, topic, rationale="", kind="published-mcq",
        fact=None, source_url=None, stratum=None):
    return {"id": key, "source_id": source, "split_group": group, "question_text": stem,
            "choices": choices, "correct": correct, "task": topic, "kind": kind, "fact_id": fact or key,
            "stratum": stratum or source, "source_url": source_url or SPEC[source][2], "rationale": rationale}


def walk(parts):
    for p in parts:
        yield p
        yield from walk(p.get("parts", []))


def strip_insert(prose: str) -> str:
    prose = re.sub(r"\{\{\s*insert:\s*param,[^{}]+\}\}", "[organization-defined value]", prose)
    return clean(re.sub(r"\[([^\]]+)\]\(#[^)]+\)", r"\1", prose)).rstrip(" ;.")


def oscal_entries(path, source):
    catalog = json_read(path)["catalog"]
    for group in catalog["groups"]:
        def visit(controls, anchor=None, heading=None):
            for c in controls:
                key = c["id"]
                root, name = anchor or key, c["title"]
                title = heading if source == "nist218" and heading else name
                statement = []
                evidence = []
                for part in c.get("parts", []):
                    if part["name"] == "statement":
                        statement.extend(strip_insert(p.get("prose", "")) for p in walk([part]))
                    if part["name"] == "assessment-method" and "-examine" in part.get("id", ""):
                        for p in part.get("parts", []):
                            evidence.extend(strip_insert(x) for x in p.get("prose", "").splitlines()
                                            if x.strip() and not x.lower().startswith(("other relevant", "system security plan")))
                statement = [s for s in statement if safe_piece(s, 8, 38)
                             and s.count("[organization-defined value]") <= 1
                             and not re.search(r"\b(?:as specified above|one or more of the following|\d\.[a-z]\b)", s, re.I)]
                evidence = [s for s in evidence if safe_piece(s, 4, 24)
                            and word_key(s) not in {"system configuration settings and associated documentation",
                                                    "system design documentation"}]
                if statement and not REJECT_PROSE.search(title):
                    yield {"key": key, "group": f"{source}:{root}", "category": f"{source}:{group['id']}",
                           "title": title, "statement": statement[0], "evidence": evidence}
                yield from visit(c.get("controls", []), root, heading or name)
        yield from visit(group["controls"])


def structured_rows(path, source):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if source == "asvs":
                key, parent, cat, title = (r[k] for k in ("req_id", "section_id", "chapter_id", "section_name"))
                prose = clean(r["req_description"]).rstrip(".")
            else:
                key, cat = r["ID"], r["D3FEND Tactic"]
                title = next((r[k] for k in ("D3FEND Technique Level 1", "D3FEND Technique Level 0",
                                             "D3FEND Technique") if r[k].strip()), "")
                parent = r["D3FEND Technique"] or r["D3FEND Technique Level 0"] or key
                prose = clean(r["Definition"]).rstrip(".")
                if cat not in {"Model", "Harden", "Detect", "Isolate", "Evict", "Restore"}:
                    continue
            if key and title and safe_piece(prose, 7, 40) and not REJECT_PROSE.search(title):
                yield {"key": key, "group": f"{source}:{parent}", "category": f"{source}:{cat}",
                       "title": title, "statement": prose, "evidence": []}


def ocsf_entries(path):
    defensive = re.compile(
        r"(?:access|act(?:or|ivity)|alert|anomaly|asset|audit|auth|cert|classif|confidence|"
        r"detect|dns|endpoint|event|evid|file|finding|hash|identity|incident|"
        r"ioc|issuer|log|malware|mitigat|network|observ|permission|policy|"
        r"remediat|reputation|risk|scan|security|session|severity|signature|"
        r"status|threat|time|tls|user|verdict|vulnerab)"
    )
    forbidden = re.compile(r"(?:credential|secret|token|exploit|payload|password|script|command|attack|"
                           r"bypass|implant|evasion|virus|agentless|intercept|instrument)")
    with zipfile.ZipFile(path) as archive:
        dictionary = json.loads(archive.read("ocsf-schema-1.7.0/dictionary.json"))
    for key, attrs in dictionary["attributes"].items():
        if not defensive.search(key) or forbidden.search(key):
            continue
        prose = clean(re.sub(r"<[^>]+>", "", attrs.get("description", ""))).rstrip(".")
        if not safe_piece(prose, 7, 38) or forbidden.search(prose.lower()) or "specific usage" in prose.lower():
            continue
        base = re.sub(r"^(?:src|dst|source|destination|start|end)_", "", key)
        base = re.sub(r"_(?:type|id|uid|name|level|count|t|time|code)$", "", base)
        yield {"key": key, "group": f"ocsf:{base}", "category": "ocsf:" + attrs.get("type", "other"),
               "title": key, "statement": prose, "evidence": []}


def held(group):
    return int(order("held:" + group)[:6], 16) % 10 == 0


def compatible_options(correct, pool, pivot, *, prefer_same, evidence_keys=()):
    terms = set(word_key(correct).split())
    unique = {word_key(correct), *evidence_keys}
    choices = [correct]
    for candidate, category, key in sorted(
        pool,
        key=lambda t: (int(prefer_same != (t[1] == pivot["category"])),
                       -len(terms & set(word_key(t[0]).split())), order(pivot["key"] + t[2])),
    ):
        norm = word_key(candidate)
        if not norm or norm in unique:
            continue
        if norm in word_key(pivot["statement"]):
            continue
        if not 0.42 <= len(norm) / max(1, len(word_key(correct))) <= 2.4:
            continue
        unique.add(norm)
        choices.append(candidate)
        if len(choices) == 4:
            return choices
    return []


def defensive_candidates(entries, source, split):
    usable = [e for e in entries if held(e["group"]) == (split == "dev")]
    for e in usable:
        key, title, statement = e["key"], e["title"], e["statement"]
        group = e["group"]
        label = {"nist53": "NIST SP 800-53", "nist218": "NIST SSDF", "ocsf": "OCSF",
                 "asvs": "OWASP ASVS", "d3csv": "MITRE D3FEND"}[source]
        peers = [p for p in usable if p["group"] != group]
        def make(tag, stem, choices, gold, rationale=""):
            return row(f"{source}:{key}:{tag}", source, group, stem, choices, gold, "defensive",
                       rationale, tag, f"{source}:{key}", stratum=f"{source}:{e['category']}")
        if word_key(title) not in word_key(statement):
            opts = compatible_options(title, ((p["title"], p["category"], p["key"]) for p in peers),
                                      e, prefer_same=source in {"nist53", "d3csv", "ocsf"})
            if opts:
                lead = (f"Which {label} telemetry field best matches this description?"
                        if source == "ocsf" else f"Which {label} entry best matches this defensive objective?")
                yield make("identify-field" if source == "ocsf" else "identify-control", f"{lead} {statement}",
                           opts, title)
        opts = compatible_options(statement, ((p["statement"], p["category"], p["key"]) for p in peers),
                                  e, prefer_same=True)
        if opts:
            lead = (f"In OCSF, which description best matches the telemetry field {key}?" if source == "ocsf"
                    else f"In {label}, which defensive requirement is listed under {title} ({key})?")
            yield make("telemetry-meaning" if source == "ocsf" else "match-requirement",
                       lead, opts, statement)
        if e["evidence"]:
            gold = max(e["evidence"], key=lambda s: (len(set(word_key(title).split()) & set(word_key(s).split())),
                                                     -len(s)))
            opts = compatible_options(gold, ((v, p["category"], p["key"] + v) for p in peers
                                               for v in p["evidence"][:2]), e, prefer_same=True,
                                      evidence_keys={word_key(v) for v in e["evidence"]})
            if opts:
                yield make("assessment-evidence",
                           f"Which item is listed as an object to examine when assessing {label} {title} ({key})?",
                           opts, gold)


def read_general(path, source):
    import pyarrow.parquet as pq

    for i, r in enumerate(pq.read_table(path).to_pylist()):
        if source.startswith("cs_"):
            key = "commonsense:" + r["id"]
            choices, labels = r["choices"]["text"], r["choices"]["label"]
            if len(choices) != 5 or len(labels) != len(choices) or r["answerKey"] not in labels:
                continue
            gold = choices[labels.index(r["answerKey"])]
            drop = min((j for j, label in enumerate(labels) if label != r["answerKey"]),
                       key=lambda j: order(key + labels[j]))
            choices = [choice for j, choice in enumerate(choices) if j != drop]
            group = "commonsense:" + word_key(r["question_concept"])
        else:
            key = f"{source}:{i:05d}"
            gold = r["correct_answer"]
            choices = [gold, *(r[f"distractor{j}"] for j in range(1, 4))]
            group = key
        yield row(key, source, group, clean(r["question"]), choices, gold, "general")


def parse_openstax(problem, solution):
    matches = list(OPTIONS_LINE.finditer(problem))
    label = re.fullmatch(r"([A-D])(?:[.)]|[.)]\s+(.+))?", solution.strip(), re.S)
    if len(matches) != 4 or [m[1] for m in matches] != list(LETTERS) or not label:
        return None
    stem = clean(problem[:matches[0].start()])
    choices = [clean(problem[m.end():matches[i + 1].start() if i + 1 < 4 else len(problem)])
               for i, m in enumerate(matches)]
    correct = choices[LETTERS.index(label[1])]
    if label[2] and word_key(label[2]) != word_key(correct):
        return None
    if DEPENDENT.search(" ".join([stem, *choices])) or not 18 <= len(stem) <= 420:
        return None
    return stem, choices, correct


def read_openstax(path):
    books = json_read(path)
    for name in OPENSTAX_BOOKS:
        for chapter, section in books[name]["chapters"].items():
            group = f"openstax:{name}:{chapter}"
            for r in section.get("exercises", []):
                if r.get("exercise_images") or not r.get("has_solution") or not r.get("solution_text"):
                    continue
                parsed = parse_openstax(r["problem_text"], r["solution_text"])
                if parsed:
                    key = f"{group}:{r['exercise_id']}"
                    yield row(key, "openstax", group, *parsed, "general", stratum=name)


def diversified(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["stratum"]].append(r)
    for queue in groups.values():
        queue.sort(key=lambda r: order(r["id"]), reverse=True)
    while groups:
        for key in sorted(list(groups), key=order):
            yield groups[key].pop()
            if not groups[key]:
                del groups[key]


class Audit:
    def __init__(self, benchmark):
        self.index = OverlapIndex(benchmark, threshold=0.45)
        self.stems = {word_key(r["question_text"]) for r in benchmark}
        self.benchmark_opts = {option_key(r) for r in benchmark}
        self.docs = {document(r["source_url"]) for r in benchmark if r.get("source_url")}
        self.ids = set()
        self.rejections = Counter()
        self.facts = Counter()
        self.train_groups = set()

    def take(self, pool, count, split):
        picked = []
        for r in diversified(pool):
            if len(picked) >= count:
                break
            q = word_key(r["question_text"])
            opts = option_key(r)
            if (not q or len(opts) != 4 or len(set(opts)) != 4 or not all(opts)
                    or max(map(len, r["choices"])) > 340
                    or (r["task"] == "general" and (DEPENDENT.search(r["question_text"])
                                                   or any(ORDER_DEPENDENT.search(c) for c in r["choices"])))):
                reason = "invalid_or_context_dependent"
            elif split == "dev" and r["split_group"] in self.train_groups:
                reason = "split_source_overlap"
            elif q in self.stems or r["id"] in self.ids or self.facts[r["fact_id"]] >= 2:
                reason = "duplicate_or_fact_cap"
            elif (opts in self.benchmark_opts or document(r["source_url"]) in self.docs
                  or self.index.matches(r["question_text"])
                  or any(self.index.matches(t) for t in r["choices"] if len(t) >= 50)):
                reason = "benchmark_overlap"
            else:
                picked.append(r)
                self.stems.add(q)
                self.ids.add(r["id"])
                self.facts[r["fact_id"]] += 1
                if split == "train":
                    self.train_groups.add(r["split_group"])
                continue
            self.rejections[reason] += 1
        return picked


def format_data(rows):
    items = []
    for i, r in enumerate(rows):
        key, correct = r["id"], r["correct"]
        distractors = sorted((c for c in r["choices"] if c != correct), key=lambda c: order(key + c))
        answer = LETTERS[i % 4]
        distractors.insert(i % 4, correct)
        prompt = ("Choose the single best answer. Start with its letter, then give the answer text.\n\n"
                  + r["question_text"] + "\n\n"
                  + "\n".join(f"{k}. {c}" for k, c in zip(LETTERS, distractors)))
        item = {k: v for k, v in r.items() if k not in {"correct", "choices", "rationale"}}
        item.update(answer=answer, choices=distractors, topic=r["task"], validation_status="source_verified",
                    messages=[{"role": "user", "content": prompt},
                              {"role": "assistant", "content": answer + "\n" + correct}])
        items.append(item)
    return items


def build(inputs: Path, data: Path, output: Path):
    paths = {name: inputs / f"knowledge_full_{name}.{info[0]}" for name, info in SPEC.items()}
    extra = {"arc_train": inputs / "knowledge_pilot_arc_train.parquet",
             "arc_validation": inputs / "knowledge_pilot_arc_validation.parquet",
             "tiny_audit": inputs / "knowledge_pilot_tinymmlu_audit_only.parquet"}
    for name, want in {**EXPECTED_HASHES, **{k: v[1] for k, v in SPEC.items()}}.items():
        if sha256_file((paths | extra)[name]) != want:
            raise ValueError(f"Pinned source fingerprint differs: {name}")
    cti = data / "eval_raw/cti-mcq.tsv"
    audit = Audit(read_audit_inputs(cti, extra["tiny_audit"]))
    hand = read_defensive(data / "knowledge_pilot/defensive.psv")["train"]
    hand = [row(r["id"], "manual", r["split_group"], r["question_text"], r["choices"], r["correct"],
                "defensive", source_url=r["source_url"], kind="authored-application", stratum=r["source_id"])
            for r in hand]
    control_sources = ("nist53", "asvs", "d3csv", "nist218", "ocsf")
    entities = {k: list(oscal_entries(paths[k], k) if k.startswith("nist")
                        else ocsf_entries(paths[k]) if k == "ocsf" else structured_rows(paths[k], k))
                for k in control_sources}
    openq = list(read_openstax(paths["openstax"]))
    payload = {}
    for split in ("train", "dev"):
        cyber_n, general_n = (TARGETS[split][key] for key in ("defensive", "general"))
        cyber = audit.take(hand, len(hand), split) if split == "train" else []
        cyber_pool = {k: list(defensive_candidates(entities[k], k, split)) for k in control_sources}
        print(split, "defensive candidates", {k: len(v) for k, v in cyber_pool.items()}, flush=True)
        caps = {"nist53": 1390, "asvs": 370, "d3csv": 300, "nist218": 95, "ocsf": 420} if split == "train" else {
            "nist53": 40, "asvs": 16, "d3csv": 16, "nist218": 8, "ocsf": 20}
        for key in control_sources:
            cyber.extend(audit.take(cyber_pool[key], min(caps[key], cyber_n - len(cyber)), split))
        if len(cyber) < cyber_n:
            for key in ("ocsf", "asvs", "d3csv", "nist218", "nist53"):
                cyber.extend(audit.take(cyber_pool[key], cyber_n - len(cyber), split))
        val = split == "dev"
        arc = read_arc(extra["arc_validation" if val else "arc_train"], "validation" if val else "train")
        for r in arc:
            r.update(kind="published-mcq", fact_id=r["id"], stratum="arc", source_id="arc")
        cs = "cs_" + ("val" if val else "train")
        sciq = "sciq_" + ("val" if val else "train")
        general = []
        for candidates, quota in (
            (arc, 25 if val else 950),
            (read_general(paths[cs], cs), 25 if val else 800),
            ([r for r in openq if held(r["split_group"]) == val], 50 if val else 750),
        ):
            general.extend(audit.take(candidates, quota, split))
        if len(general) < general_n:
            general.extend(audit.take(read_general(paths[sciq], sciq), general_n - len(general), split))
        print(split, "selected", dict(Counter(r["source_id"] for r in cyber + general)), flush=True)
        if len(cyber) != cyber_n or len(general) != general_n:
            raise ValueError(f"Unfilled {split} quota: defensive {len(cyber)}/{cyber_n}, general {len(general)}/{general_n}")
        payload[split] = sorted(format_data(cyber) + format_data(general), key=lambda r: order(r["id"]))
        validate_training_rows(payload[split], sum(TARGETS[split].values()))
    validate_sft_splits(payload["train"], payload["dev"])
    output.mkdir(parents=True, exist_ok=False)
    splits = {}
    for name, records in payload.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, records)
        splits[name] = {"rows": len(records), "sha256": sha256_file(path),
                        "sources": dict(Counter(r["source_id"] for r in records)),
                        "question_kinds": dict(Counter(r["kind"] for r in records)),
                        "defensive_facts": len({r["fact_id"] for r in records if r["task"] == "defensive"})}
    manifest = {"format": "navi_knowledge_full_v1", "model": BASE_MODEL, "revision": BASE_REVISION,
                "splits": splits, "source_specs": SPEC, "arc": [ARC_REPO, ARC_REVISION],
                "input_hashes": {k: sha256_file(p) for k, p in (paths | extra | {"cti_audit": cti}).items()},
                "audit": {"benchmark_labels_used": False, "benchmark_rows": 2600,
                          "max_questions_per_defensive_fact": 2, "rejections": dict(audit.rejections),
                          "method": "Lexical, shared-document and option-set screening; no benchmark rows shipped.",
                          "limitations": "Template-derived controls are not expert-written scenarios; neither semantic overlap nor parent pretraining is ruled out."}}
    write_json(output / "manifest.json", manifest)
    print(json.dumps(splits, indent=2))


def verify(bundle: Path, expected: str):
    path = bundle / "manifest.json"
    if sha256_file(path) != expected:
        raise ValueError("Run manifest fingerprint mismatch")
    m = json_read(path)
    if (m["format"], m["model"], m["revision"]) != ("navi_knowledge_full_v1", BASE_MODEL, BASE_REVISION):
        raise ValueError("Unrecognized configuration")
    splits = {}
    for split, quotas in TARGETS.items():
        path = bundle / f"{split}.jsonl"
        if sha256_file(path) != m["splits"][split]["sha256"]:
            raise ValueError(f"Frozen hash mismatch for {split}")
        splits[split] = read_jsonl(path)
        validate_training_rows(splits[split], sum(quotas.values()))
        if Counter(r["task"] for r in splits[split]) != quotas:
            raise ValueError(f"Frozen topic totals differ for {split}")
    validate_sft_splits(splits["train"], splits["dev"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("build")
    prep.add_argument("--inputs", type=Path, default=Path("tmp"))
    prep.add_argument("--data", type=Path, default=Path("data"))
    prep.add_argument("--output", type=Path, required=True)
    for mode in ("verify", "score-dev"):
        nxt = sub.add_parser(mode)
        nxt.add_argument("--bundle", type=Path, required=True)
        nxt.add_argument("--manifest-sha256", required=True)
        if mode == "score-dev":
            nxt.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "build":
        build(args.inputs, args.data, args.output)
    else:
        verify(args.bundle, args.manifest_sha256)
        if args.mode == "score-dev":
            score_development(args.bundle, args.train)


if __name__ == "__main__":
    main()
