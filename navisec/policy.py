"""Small, explicitly defined policy language for verifiable IAM decisions."""

from __future__ import annotations

from typing import Any


def matching_rule(rule: dict[str, Any], request: dict[str, Any]) -> bool:
    """A rule matches only if all named fields and conditions match."""
    role = rule.get("role", "*")
    if role != "*" and role not in request["roles"]:
        return False
    for field in ("action", "resource"):
        expected = rule.get(field, "*")
        if expected != "*" and expected != request[field]:
            return False
    return all(request.get(key) == value for key, value in rule.get("conditions", {}).items())


def evaluate_policy(rules: list[dict[str, Any]], request: dict[str, Any]) -> tuple[str, str]:
    """An explicit deny wins; otherwise any allow wins; otherwise deny."""
    matched = [rule for rule in rules if matching_rule(rule, request)]
    for rule in matched:
        if rule["effect"] == "DENY":
            return "DENY", f"Explicit deny rule {rule['id']} matches."
    for rule in matched:
        if rule["effect"] == "ALLOW":
            return "ALLOW", f"Allow rule {rule['id']} matches and no deny rule matches."
    return "DENY", "No allow rule matches; default deny applies."


def validate_rules(rules: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    for rule in rules:
        if rule.get("effect") not in {"ALLOW", "DENY"}:
            raise ValueError("Rule effect must be ALLOW or DENY")
        if not isinstance(rule.get("id"), str) or rule["id"] in ids:
            raise ValueError("Rule IDs must be unique strings")
        ids.add(rule["id"])
        if not isinstance(rule.get("conditions", {}), dict):
            raise ValueError("Rule conditions must be a mapping")
