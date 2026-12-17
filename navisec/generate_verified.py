"""Generate deterministic, independently scored SFT examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from navisec.cvss import ORDER, PR_WEIGHTS, WEIGHTS, format_vector, score_cvss31
from navisec.policy import evaluate_policy, validate_rules


ROLES = ("analyst", "responder", "auditor", "operator", "guest")
ACTIONS = ("read", "update", "rotate")
RESOURCES = ("incident_report", "audit_log", "service_credential")


def random_rules(rng: random.Random) -> list[dict]:
    rules = []
    for index in range(3):
        rules.append({
            "id": f"allow_{index + 1}",
            "effect": "ALLOW",
            "role": rng.choice(ROLES[:-1]),
            "action": rng.choice(ACTIONS),
            "resource": rng.choice(RESOURCES),
            "conditions": {"mfa": True} if rng.choice((True, False)) else {},
        })
    rules.append({
        "id": "deny_inactive",
        "effect": "DENY",
        "role": "*",
        "action": "*",
        "resource": "*",
        "conditions": {"active": False},
    })
    rules.append({
        "id": "deny_break_glass",
        "effect": "DENY",
        "role": "*",
        "action": rng.choice(ACTIONS),
        "resource": rng.choice(RESOURCES),
        "conditions": {"break_glass": True},
    })
    return rules


def _id(prefix: str, payload: object) -> str:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _example(prompt: str, answer: str, topic: str, source: str, group: str) -> dict:
    payload = {"prompt": prompt, "answer": answer, "group": group}
    return {
        "id": _id(topic, payload),
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "topic": topic,
        "source_id": source,
        "source_version": "1",
        "license": "project-generated",
        "teacher_model": None,
        "prompt_version": "verified-v1",
        "validation_status": "programmatically_verified",
        "split_group": group,
    }


def policy_examples(count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    while len(rows) < count and attempts < count * 100:
        attempts += 1
        rules = random_rules(rng)
        validate_rules(rules)
        target = "ALLOW" if len(rows) % 2 == 0 else "DENY"
        if target == "ALLOW":
            chosen = rng.choice(rules[:3])
            request = {
                "roles": sorted({chosen["role"], *rng.sample(ROLES, rng.randint(0, 2))}),
                "action": chosen["action"],
                "resource": chosen["resource"],
                "mfa": True,
                "active": True,
                "break_glass": False,
            }
        else:
            request = {
                "roles": sorted(rng.sample(ROLES, rng.randint(1, 3))),
                "action": rng.choice(ACTIONS),
                "resource": rng.choice(RESOURCES),
                "mfa": rng.choice([True, False]),
                "active": rng.choice([True, False]),
                "break_glass": rng.choice([True, False]),
            }
        fingerprint = json.dumps({"rules": rules, "request": request}, sort_keys=True)
        if fingerprint in seen:
            continue
        decision, reason = evaluate_policy(rules, request)
        if decision != target:
            continue
        seen.add(fingerprint)
        prompt = (
            "Identity policy task. Rules match exact actions/resources and roles in the request. "
            "A '*' matches anything; all conditions must match. Explicit DENY overrides ALLOW; "
            "without ALLOW the decision is DENY.\nRules: "
            + json.dumps(rules, sort_keys=True)
            + "\nRequest: "
            + json.dumps(request, sort_keys=True)
            + "\nGive the decision and a brief reason."
        )
        answer = f"{decision}. {reason}"
        rows.append(_example(prompt, answer, "identity_policy", "policy_interpreter_v1", _id("policy-scenario", fingerprint)))
    if len(rows) != count:
        raise RuntimeError(f"Only {len(rows)} unique balanced policy cases available for requested {count}")
    rng.shuffle(rows)
    return rows


def cvss_examples(count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    while len(rows) < count:
        scope = rng.choice(["U", "C"])
        metrics = {key: rng.choice(tuple(WEIGHTS[key])) for key in WEIGHTS}
        metrics["S"] = scope
        metrics["PR"] = rng.choice(tuple(PR_WEIGHTS[scope]))
        vector = format_vector(metrics)
        if vector in seen:
            continue
        seen.add(vector)
        score = score_cvss31(vector)
        prompt = f"Using CVSS v3.1, calculate the base score for {vector}. Give one decimal place."
        rows.append(_example(prompt, f"{score:.1f}", "cvss31", "FIRST_CVSS_v3.1", vector))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/verified"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    policy = policy_examples(1500 + 100 + 200, args.seed)
    cvss = cvss_examples(500 + 100, args.seed + 1)
    write_jsonl(args.output / "policy_train.jsonl", policy[:1500])
    write_jsonl(args.output / "policy_dev.jsonl", policy[1500:1600])
    write_jsonl(args.output / "policy_test.jsonl", policy[1600:])
    write_jsonl(args.output / "cvss_train.jsonl", cvss[:500])
    write_jsonl(args.output / "cvss_dev.jsonl", cvss[500:])
    print(json.dumps({"policy_train": 1500, "policy_dev": 100, "policy_test": 200, "cvss_train": 500, "cvss_dev": 100}))


if __name__ == "__main__":
    main()
