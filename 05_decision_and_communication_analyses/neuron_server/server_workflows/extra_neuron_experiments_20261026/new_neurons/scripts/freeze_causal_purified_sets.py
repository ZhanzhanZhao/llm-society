#!/usr/bin/env python3
"""Freeze sign-purified raw neuron sets before final causal-validation replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-means", type=Path, required=True)
    parser.add_argument("--sign-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.raw_means.read_text(encoding="utf-8"))
    audit = json.loads(args.sign_audit.read_text(encoding="utf-8"))
    output = {
        "status": "causal_sign_purified_before_replay",
        "sign_config": audit["config"],
        "inputs": {
            "raw_means_sha256": hashlib.sha256(args.raw_means.read_bytes()).hexdigest(),
            "sign_audit_sha256": hashlib.sha256(args.sign_audit.read_bytes()).hexdigest(),
        },
        "constructs": {},
    }
    for name, result in audit["constructs"].items():
        passed_ids = {(item["layer"], item["neuron"]) for item in result["passed_neurons"]}
        source = raw["constructs"][name]
        neurons = [
            item for item in source["neurons"] if (item["layer"], item["neuron"]) in passed_ids
        ]
        output["constructs"][name] = {
            "positive_n": source["positive_n"],
            "negative_n": source["negative_n"],
            "neurons": neurons,
        }
    canonical = json.dumps(output, sort_keys=True, separators=(",", ":"))
    output["purified_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "purified_hash": output["purified_hash"],
        "sizes": {name: len(value["neurons"]) for name, value in output["constructs"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
