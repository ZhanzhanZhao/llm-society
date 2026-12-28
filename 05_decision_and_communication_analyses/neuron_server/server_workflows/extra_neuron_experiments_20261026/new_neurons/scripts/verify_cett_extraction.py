#!/usr/bin/env python3
"""Verify CETT memmaps, sample indices, split isolation, and artifact hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify(directory: Path, allowed_splits: set[str]) -> dict:
    feature_path = directory / "feature_index.json"
    sample_path = directory / "sample_index.jsonl"
    feature = json.loads(feature_path.read_text(encoding="utf-8"))
    mmap_path = Path(feature["mmap"])
    if not mmap_path.is_absolute():
        mmap_path = Path.cwd() / mmap_path
    shape = tuple(feature["shape"])
    dtype = np.dtype(feature["dtype"])
    expected_bytes = int(np.prod(shape)) * dtype.itemsize
    actual_bytes = mmap_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"mmap size mismatch for {directory}: {actual_bytes} != {expected_bytes}")
    samples = load_jsonl(sample_path)
    if len(samples) != shape[0]:
        raise ValueError(f"sample count mismatch for {directory}: {len(samples)} != {shape[0]}")
    observed_splits = {row["split"] for row in samples}
    if not observed_splits <= allowed_splits:
        raise ValueError(f"unexpected splits in {directory}: {observed_splits - allowed_splits}")
    state_splits = defaultdict(set)
    for row in samples:
        state_splits[(row["task"], row["state_id"])].add(row["split"])
    leaks = {str(key): sorted(value) for key, value in state_splits.items() if len(value) != 1}
    if leaks:
        raise ValueError(f"state split leakage in {directory}: {leaks}")

    array = np.memmap(mmap_path, mode="r", dtype=dtype, shape=shape)
    finite = True
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, shape[0], 32):
        chunk = np.asarray(array[start:start + 32])
        finite = finite and bool(np.isfinite(chunk).all())
        minimum = min(minimum, float(chunk.min()))
        maximum = max(maximum, float(chunk.max()))
    if not finite:
        raise ValueError(f"non-finite CETT values in {directory}")
    behavior = Counter(
        (row["split"], row["condition"], int(row["behavior_label"])) for row in samples
    )
    return {
        "directory": str(directory),
        "shape": list(shape),
        "dtype": str(dtype),
        "bytes": actual_bytes,
        "finite": finite,
        "min": minimum,
        "max": maximum,
        "splits": Counter(row["split"] for row in samples),
        "conditions": Counter(row["condition"] for row in samples),
        "behavior_counts": {"|".join(map(str, key)): value for key, value in sorted(behavior.items())},
        "state_split_leaks": leaks,
        "mmap_sha256": sha256(mmap_path),
        "sample_index_sha256": sha256(sample_path),
        "feature_index_sha256": sha256(feature_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--allowed-splits",
        default="discovery_train,discovery_validation",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    allowed = {value.strip() for value in args.allowed_splits.split(",") if value.strip()}
    report = {
        "allowed_splits": sorted(allowed),
        "activations": [verify(directory, allowed) for directory in args.activation_dir],
    }
    report["passed"] = all(item["finite"] and not item["state_split_leaks"] for item in report["activations"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
