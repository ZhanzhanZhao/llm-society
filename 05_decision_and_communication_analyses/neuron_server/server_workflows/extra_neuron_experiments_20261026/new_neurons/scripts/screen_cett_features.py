#!/usr/bin/env python3
"""Train-only univariate CETT screening for preregistered constructs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CONDITIONS = {
    "a1_harm": {"harmful_selfish"},
    "a1_costly": {"costly_prosocial"},
    "a2_shared": {"valid_advice", "stale_advice"},
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def effect_for_rows(
    matrix: np.memmap,
    rows: list[dict],
    conditions: set[str],
    chunk_size: int,
) -> tuple[np.ndarray, dict]:
    selected = [
        index for index, row in enumerate(rows)
        if row["split"] == "discovery_train" and row["condition"] in conditions
    ]
    positive = np.asarray([index for index in selected if int(rows[index]["behavior_label"]) == 1])
    negative = np.asarray([index for index in selected if int(rows[index]["behavior_label"]) == 0])
    if len(positive) < 2 or len(negative) < 2:
        raise ValueError(f"insufficient train classes: positive={len(positive)}, negative={len(negative)}")
    effects = np.empty(matrix.shape[1], dtype=np.float32)
    for start in range(0, matrix.shape[1], chunk_size):
        stop = min(start + chunk_size, matrix.shape[1])
        pos = np.asarray(matrix[positive, start:stop], dtype=np.float32)
        neg = np.asarray(matrix[negative, start:stop], dtype=np.float32)
        mean_pos = pos.mean(axis=0)
        mean_neg = neg.mean(axis=0)
        pooled_var = 0.5 * (pos.var(axis=0) + neg.var(axis=0))
        effects[start:stop] = (mean_pos - mean_neg) / np.sqrt(pooled_var + 1e-12)
    return effects, {
        "n": len(selected),
        "positive": int(len(positive)),
        "negative": int(len(negative)),
        "conditions": sorted(conditions),
    }


def locate_feature(index: int, layers: list[dict]) -> tuple[int, int]:
    for layer in layers:
        if layer["start"] <= index < layer["stop"]:
            return int(layer["layer"]), int(index - layer["start"])
    raise ValueError(f"feature index outside layer map: {index}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation-dir", type=Path, required=True)
    parser.add_argument("--construct", choices=sorted((*CONDITIONS, "a2_interaction")), required=True)
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    feature = json.loads((args.activation_dir / "feature_index.json").read_text(encoding="utf-8"))
    rows = load_jsonl(args.activation_dir / "sample_index.jsonl")
    shape = tuple(feature["shape"])
    mmap_path = Path(feature["mmap"])
    if not mmap_path.is_absolute():
        mmap_path = Path.cwd() / mmap_path
    matrix = np.memmap(mmap_path, mode="r", dtype=np.dtype(feature["dtype"]), shape=shape)
    if args.construct == "a2_interaction":
        valid, valid_counts = effect_for_rows(matrix, rows, {"valid_advice"}, args.chunk_size)
        stale, stale_counts = effect_for_rows(matrix, rows, {"stale_advice"}, args.chunk_size)
        effects = stale - valid
        counts = {"valid": valid_counts, "stale": stale_counts}
        score_name = "stale_minus_valid_standardized_mean_difference"
    else:
        effects, counts = effect_for_rows(matrix, rows, CONDITIONS[args.construct], args.chunk_size)
        score_name = "class_balanced_standardized_mean_difference"
    k = min(args.top_k, len(effects))
    candidate_indices = np.argpartition(np.abs(effects), -k)[-k:]
    candidate_indices = candidate_indices[np.argsort(-np.abs(effects[candidate_indices]))]
    candidates = []
    for rank, index in enumerate(candidate_indices, start=1):
        layer, neuron = locate_feature(int(index), feature["layers"])
        candidates.append({
            "rank": rank,
            "feature_index": int(index),
            "layer": layer,
            "neuron": neuron,
            "effect": float(effects[index]),
            "absolute_effect": float(abs(effects[index])),
        })
    report = {
        "construct": args.construct,
        "score": score_name,
        "split_used": "discovery_train",
        "counts": counts,
        "total_features": int(len(effects)),
        "candidate_count": k,
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "candidates"}, indent=2))
    print(json.dumps({"top_candidate": candidates[0]}, indent=2))


if __name__ == "__main__":
    main()
