"""CVSS v3.1 base-vector scorer following FIRST's published formula."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING


WEIGHTS = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2},
    "AC": {"L": 0.77, "H": 0.44},
    "UI": {"N": 0.85, "R": 0.62},
    "C": {"N": 0.0, "L": 0.22, "H": 0.56},
    "I": {"N": 0.0, "L": 0.22, "H": 0.56},
    "A": {"N": 0.0, "L": 0.22, "H": 0.56},
}
PR_WEIGHTS = {
    "U": {"N": 0.85, "L": 0.62, "H": 0.27},
    "C": {"N": 0.85, "L": 0.68, "H": 0.5},
}
ORDER = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")


def parse_vector(vector: str) -> dict[str, str]:
    parts = vector.split("/")
    if not parts or parts[0] != "CVSS:3.1":
        raise ValueError("Expected a CVSS:3.1 base vector")
    result: dict[str, str] = {}
    for part in parts[1:]:
        key, separator, value = part.partition(":")
        if not separator or key in result or key not in ORDER:
            raise ValueError(f"Invalid metric {part!r}")
        result[key] = value
    if set(result) != set(ORDER):
        raise ValueError("Vector must contain each base metric exactly once")
    if result["S"] not in PR_WEIGHTS:
        raise ValueError("Scope must be U or C")
    for key in WEIGHTS:
        if result[key] not in WEIGHTS[key]:
            raise ValueError(f"Invalid value for {key}")
    if result["PR"] not in PR_WEIGHTS[result["S"]]:
        raise ValueError("Invalid privileges-required value")
    return result


def score_cvss31(vector: str) -> float:
    metric = parse_vector(vector)
    isc = 1.0
    for key in ("C", "I", "A"):
        isc *= 1.0 - WEIGHTS[key][metric[key]]
    isc = 1.0 - isc
    if metric["S"] == "U":
        impact = 6.42 * isc
    else:
        impact = 7.52 * (isc - 0.029) - 3.25 * (isc - 0.02) ** 15
    if impact <= 0:
        return 0.0
    exploitability = (
        8.22
        * WEIGHTS["AV"][metric["AV"]]
        * WEIGHTS["AC"][metric["AC"]]
        * PR_WEIGHTS[metric["S"]][metric["PR"]]
        * WEIGHTS["UI"][metric["UI"]]
    )
    subtotal = min(impact + exploitability, 10.0)
    if metric["S"] == "C":
        subtotal = min(1.08 * (impact + exploitability), 10.0)
    return float(Decimal(str(subtotal)).quantize(Decimal("0.1"), rounding=ROUND_CEILING))


def format_vector(metrics: dict[str, str]) -> str:
    return "CVSS:3.1/" + "/".join(f"{key}:{metrics[key]}" for key in ORDER)
