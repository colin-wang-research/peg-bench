#!/usr/bin/env python3
"""Verify the public November snapshot without loading fitted model pickles."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    snapshot = root / "evidence/completed_20261103"
    manifest = json.loads((snapshot / "PUBLIC_MANIFEST.json").read_text())
    failures = []
    for name, record in manifest["files"].items():
        path = snapshot / name
        if not path.is_file():
            failures.append({"path": name, "error": "missing"})
            continue
        data = path.read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            failures.append({"path": name, "error": "size or SHA-256 mismatch"})
    source_manifest = root / "research/kdd2027/SOURCE_MANIFEST.json"
    print(json.dumps({
        "passed": not failures,
        "files_checked": len(manifest["files"]),
        "omitted_regenerable_inputs": len(manifest["omitted_regenerable_profile_inputs"]),
        "source_manifest": str(source_manifest.relative_to(root)),
        "failures": failures,
        "scope": "Archive integrity only; numerical checks and reproduction commands are documented separately.",
    }, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
