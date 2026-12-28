#!/usr/bin/env python3
"""Freeze state-level membership for all CETT v1 source-task splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-version", default="cett_v1")
    parser.add_argument("--a1", type=Path, default=Path("cett_v1/data/a1_states.jsonl"))
    parser.add_argument("--a2", type=Path, default=Path("cett_v1/data/a2_states.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("cett_v1/data/split_manifest.json"))
    args = parser.parse_args()

    manifest = {"analysis_version": args.analysis_version, "tasks": {}}
    for name, path in (("A1", args.a1), ("A2", args.a2)):
        rows = load(path)
        state_splits = defaultdict(set)
        for row in rows:
            state_splits[str(row["state_id"])].add(row["split"])
        leaks = {state: sorted(splits) for state, splits in state_splits.items() if len(splits) != 1}
        if leaks:
            raise ValueError(f"{name} state split leakage: {leaks}")
        splits = defaultdict(list)
        for state, values in state_splits.items():
            splits[next(iter(values))].append(state)
        manifest["tasks"][name] = {
            "path": str(path),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_records": len(rows),
            "n_states": len(state_splits),
            "splits": {key: sorted(values, key=int) for key, values in sorted(splits.items())},
        }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} sha256={manifest['manifest_hash']}")


if __name__ == "__main__":
    main()
