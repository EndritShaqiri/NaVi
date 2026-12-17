"""Source-extractive supervision from pinned official ATT&CK and CWE records."""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from zipfile import ZipFile

from navisec.knowledge_pilot import document
from navisec.prepare_public import digest, sha256_file

ATTACK_REVISION = "a8db2f52eb933c9c99060c123e088b3326d3a607"
ATTACK_HASH = "539a843a7b53ed9749740b2123dddae3726b1a4831841c32aca740b011b910b5"
CWE_HASH = "bcda44c9abf61ff977f50c3c6649eea5a97a7b0626b0396c2c3ec4bfb973a3dc"


def excerpt(text, minimum=12, maximum=240):
    from navisec.v3_data import clean, BAD
    text = re.sub(r"\(Citation: [^)]*\)", "", text)
    text = clean(text)
    if BAD.search(text) or "http" in text or re.search(r"\b(?:above|below|the following table)\b", text, re.I):
        return None
    if len(text.split()) > maximum:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        kept = []
        for sentence in sentences:
            if len(" ".join(kept + [sentence]).split()) > maximum:
                break
            kept.append(sentence)
        text = " ".join(kept)
    return text if minimum <= len(text.split()) <= maximum and text.endswith((".", "!", "?")) else None


def cwe_records(path, blocked, audit):
    if sha256_file(path) != CWE_HASH:
        raise ValueError("Pinned official CWE file changed")
    with ZipFile(path) as z:
        root = ET.fromstring(z.read("cwec_v5.0.xml"))
    ns = {"c": root.tag.split("}")[0][1:]}
    if root.attrib["Version"] != "5.0":
        raise ValueError("Unexpected CWE release")
    def content(node, selector):
        element = node.find(selector, ns)
        return " ".join(element.itertext()).strip() if element is not None else ""
    for w in root.findall(".//c:Weakness", ns):
        if w.attrib["Status"] in {"Deprecated", "Obsolete"}:
            continue
        key = "CWE-" + w.attrib["ID"]
        url = f"https://cwe.mitre.org/data/definitions/{w.attrib['ID']}.html"
        if document(url) in blocked:
            audit["official_protected_source_document"] += 1
            continue
        title = w.attrib["Name"]
        desc = content(w, "c:Description")
        more = content(w, "c:Extended_Description") or content(w, "c:Background_Details/c:Background_Detail")
        evidence = excerpt(desc + " " + more)
        if evidence:
            yield {"key": key + ":explain", "group": key, "title": title, "kind": "CWE",
                   "prompt": f"Explain the weakness {title} ({key}) and its security implications.",
                   "answer": evidence, "url": url, "revision": "5.0 (2026-10-28)", "type": "weakness_explanation"}
        for i, m in enumerate(w.findall("c:Potential_Mitigations/c:Mitigation", ns)[:2]):
            text = excerpt(content(m, "c:Description"))
            if text:
                phase = ", ".join("".join(p.itertext()) for p in m.findall("c:Phase", ns))
                strategy = content(m, "c:Strategy")
                focus = f" using {strategy}" if strategy else ""
                yield {"key": key + f":mitigation:{i}", "group": key, "title": title, "kind": "CWE",
                       "prompt": f"What mitigation{focus} does CWE recommend for {title} ({key}) during {phase or 'development'}?",
                       "answer": text, "url": url, "revision": "5.0 (2026-10-28)", "type": "weakness_mitigation"}
        for i, c in enumerate(w.findall("c:Common_Consequences/c:Consequence", ns)[:2]):
            text = excerpt(content(c, "c:Note"))
            scope = ", ".join("".join(n.itertext()) for n in c.findall("c:Scope", ns))
            if text and scope and scope.lower() != "other":
                yield {"key": key + f":consequence:{i}", "group": key, "title": title, "kind": "CWE",
                       "prompt": f"How can {title} ({key}) affect {scope.lower()}?",
                       "answer": text, "url": url, "revision": "5.0 (2026-10-28)", "type": "weakness_consequence"}


def attack_records(path, blocked, audit):
    if sha256_file(path) != ATTACK_HASH:
        raise ValueError("Pinned official ATT&CK file changed")
    raw = json.loads(path.read_text(encoding="utf-8"))["objects"]
    objects = {o["id"]: o for o in raw if not o.get("revoked") and not o.get("x_mitre_deprecated")}
    def ref(o):
        return next((r for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), {})
    for o in objects.values():
        if o["type"] not in {"attack-pattern", "course-of-action", "x-mitre-tactic", "x-mitre-data-component"}:
            continue
        r = ref(o)
        if not r.get("url") or document(r["url"]) in blocked:
            audit["official_protected_source_document"] += 1
            continue
        text = excerpt(o.get("description", ""))
        if text:
            yield {"key": o["id"] + ":explain", "group": o["id"], "title": o["name"], "kind": o["type"],
                   "prompt": f"Explain {o['name']} ({r.get('external_id', '')}) as documented in MITRE ATT&CK.",
                   "answer": text, "url": r["url"], "revision": ATTACK_REVISION, "type": "attack_explanation"}
    for relation in objects.values():
        if relation["type"] != "relationship" or relation.get("relationship_type") not in {"mitigates", "detects"}:
            continue
        target = objects.get(relation["target_ref"])
        source = objects.get(relation["source_ref"])
        if not target or not source or target["type"] != "attack-pattern":
            continue
        r = ref(target)
        sr = ref(source)
        if not r.get("url") or document(r["url"]) in blocked or (sr.get("url") and document(sr["url"]) in blocked):
            continue
        if relation["relationship_type"] == "mitigates":
            text = excerpt(relation.get("description", ""))
            if text:
                yield {"key": relation["id"], "group": target["id"], "title": target["name"], "kind": "mitigation-relationship",
                       "prompt": f"How can {source['name']} help mitigate {target['name']} ({r.get('external_id', '')}) according to MITRE ATT&CK?",
                       "answer": text, "url": r["url"], "revision": ATTACK_REVISION, "type": "attack_mitigation",
                       "dependencies": [source["id"]]}
        else:
            for analytic_id in source.get("x_mitre_analytic_refs", []):
                analytic = objects.get(analytic_id)
                if not analytic:
                    continue
                text = excerpt(analytic.get("description", ""))
                if not text:
                    continue
                platform = ", ".join(analytic.get("x_mitre_platforms", [])) or "the affected system"
                yield {"key": relation["id"] + ":" + analytic_id, "group": target["id"], "title": target["name"], "kind": "detection-analytic",
                       "prompt": f"What telemetry and behavior should a defender examine to detect {target['name']} ({r.get('external_id', '')}) on {platform}?",
                       "answer": text, "url": r["url"], "revision": ATTACK_REVISION, "type": "attack_detection",
                       "dependencies": [source["id"], analytic_id]}


def official_candidates(root, blocked, audit):
    from navisec.v3_data import make, order
    records = list(attack_records(root / "tmp/v3_official_attack.json", blocked, audit))
    records.extend(cwe_records(root / "tmp/v3_official_cwe.zip", blocked, audit))
    seen_answers, per_group = set(), Counter()
    for r in sorted(records, key=lambda r: order(r["key"])):
        group = "official:" + r["group"]
        # Linked records must not bring a held-out source into training.
        held = int(order("split:" + group)[:8], 16) % 20 == 0
        if any((int(order("split:official:" + dep)[:8], 16) % 20 == 0) != held for dep in r.get("dependencies", [])):
            audit["official_cross_split_dependency"] += 1
            continue
        key = digest(r["answer"].casefold())
        if key in seen_answers or per_group[group] >= 6:
            audit["official_duplicate_answer_or_group_cap"] += 1
            continue
        seen_answers.add(key)
        per_group[group] += 1
        yield make(r["key"], group, r["prompt"], r["answer"], "cybersecurity", r["url"], r["revision"],
                   "MITRE ATT&CK/CWE terms: attribution required; source notices retained in provenance", "source_verified",
                   source_title=r["title"], source_kind=r["kind"], evidence=r["answer"], evidence_sha256=digest(r["answer"]),
                   response_type=r["type"], source_dependencies=["official:" + x for x in r.get("dependencies", [])],
                   validation_method="Official structured record with cleaned, sentence-bounded source excerpt; no generated factual claims")
    audit["official_source_groups"] = len(per_group)
