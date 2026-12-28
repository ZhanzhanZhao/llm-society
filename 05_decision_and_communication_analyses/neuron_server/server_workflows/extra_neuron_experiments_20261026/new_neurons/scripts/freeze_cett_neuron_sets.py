#!/usr/bin/env python3
"""Freeze stable CETT neuron sets before causal validation is viewed."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(neurons: list[dict], limit: int) -> dict:
    selected = neurons[:limit]
    return {
        "requested_k": limit,
        "actual_k": len(selected),
        "positive": [item for item in selected if item["mean_coefficient"] > 0],
        "negative": [item for item in selected if item["mean_coefficient"] < 0],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--a1-harm", type=Path, required=True)
    parser.add_argument("--a1-costly", type=Path, required=True)
    parser.add_argument("--a2-shared", type=Path, required=True)
    parser.add_argument("--a2-interaction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    paths = {
        "a1_harm": args.a1_harm,
        "a1_costly": args.a1_costly,
        "a2_shared": args.a2_shared,
        "a2_interaction": args.a2_interaction,
    }
    models = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    stable = {
        "a1_harm": models["a1_harm"]["stable_neurons"],
        "a1_costly": models["a1_costly"]["stable_neurons"],
        "a2_shared": models["a2_shared"]["stable_neurons"],
        "a2_interaction": models["a2_interaction"]["stable_interaction_neurons"],
    }
    frozen = {
        "analysis_version": protocol["analysis_version"],
        "protocol_hash": protocol["protocol_hash"],
        "status": "p3_frozen_before_causal_validation",
        "selection_inputs": {
            name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()
        },
        "sets": {},
    }
    for name, neurons in stable.items():
        frozen["sets"][name] = {
            "stable_pool_size": len(neurons),
            "primary": compact(neurons, 32),
            "sensitivity_k16": compact(neurons, 16),
            "sensitivity_k64": compact(neurons, 64),
        }
    ids = {
        name: {(item["layer"], item["neuron"]) for item in value["primary"]["positive"] + value["primary"]["negative"]}
        for name, value in frozen["sets"].items()
    }
    frozen["primary_overlaps"] = {
        f"{left}__{right}": sorted([{"layer": layer, "neuron": neuron} for layer, neuron in ids[left] & ids[right]], key=lambda x: (x["layer"], x["neuron"]))
        for index, left in enumerate(ids)
        for right in list(ids)[index + 1:]
    }
    canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"))
    frozen["freeze_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "freeze_hash": frozen["freeze_hash"],
        "primary_sizes": {
            name: value["primary"]["actual_k"] for name, value in frozen["sets"].items()
        },
        "overlap_sizes": {name: len(value) for name, value in frozen["primary_overlaps"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
