"""Package only the reproducible code and prepared inputs needed on SCC."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


REQUIRED_DATA = (
    "data/curated/shared_train.jsonl",
    "data/curated/general_dev.jsonl",
    "data/curated/manifest.json",
    "data/eval/midway_public.jsonl",
    "data/eval/manifest.json",
    "data/eval/overlap_audit.json",
)
OPTIONAL_DATA = (
    "data/curated/main_train.jsonl",
    "data/curated/control_train.jsonl",
    "data/curated/sft_manifest.json",
    "data/curated/shared_pilot.jsonl",
    "data/curated/main_pilot.jsonl",
    "data/curated/control_pilot.jsonl",
    "data/curated/shared_phase1_manifest.json",
    "data/curated/main_phase1_manifest.json",
    "data/curated/control_phase1_manifest.json",
    "data/eval/phase1_diagnostics.jsonl",
    "data/eval/phase1_quick_diagnostics.jsonl",
    "data/eval/phase1_quick_diagnostics.manifest.json",
    "data/verified/policy_dev.jsonl",
    "data/verified/cvss_dev.jsonl",
    "PHASE1_FAST_TRACK.md",
    "data/redsage/v1/train.jsonl",
    "data/redsage/v1/dev.jsonl",
    "data/redsage/v1/manifest.json",
    "data/eval/redsage_v1/development.jsonl",
    "data/eval/redsage_v1/final.jsonl",
    "data/eval/redsage_v1/manifest.json",
    "data/eval/later_public.jsonl",
    "data/raw/redsage_conv/source_manifest.json",
    "data/redsage/repair_v1/train.jsonl",
    "data/redsage/repair_v1/dev.jsonl",
    "data/redsage/repair_v1/manifest.json",
)


def payload_paths(root: Path) -> list[Path]:
    fixed = [root / name for name in ("pyproject.toml", "README.md", *REQUIRED_DATA)]
    missing = [str(path.relative_to(root)) for path in fixed if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing SCC payload inputs: {', '.join(missing)}")
    files = fixed + list((root / "navisec").glob("*.py"))
    files += list((root / "scripts").glob("*.sh"))
    files += list((root / "tests").glob("test_*.py"))
    files += [root / name for name in OPTIONAL_DATA if (root / name).is_file()]
    if root / "navisec" / "train_sft.py" not in files:
        raise FileNotFoundError("Missing navisec/train_sft.py")
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def build_archive(root: Path, output: Path) -> dict:
    root = root.resolve()
    files = payload_paths(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "navi_scc_payload_v1",
        "files": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(root).as_posix()
            info = ZipInfo(relative, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o755 if relative.endswith(".sh") else 0o644) << 16
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
        info = ZipInfo("payload_manifest.json", date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = ZIP_DEFLATED
        archive.writestr(info, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {
        "archive": str(output.resolve()),
        "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "bytes": output.stat().st_size,
        **manifest,
    }


def verify_payload(root: Path) -> dict:
    root = root.resolve()
    manifest = json.loads((root / "payload_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "navi_scc_payload_v1":
        raise ValueError("Unrecognized SCC payload format")
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe payload file: {name}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SCC payload hash mismatch: {name}")
    return {"status": "verified", "files": len(manifest["files"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("runs/scc_upload/navi_scc_payload.zip"))
    parser.add_argument("--verify-root", type=Path)
    args = parser.parse_args()
    result = verify_payload(args.verify_root) if args.verify_root else build_archive(args.root, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
