"""Shared deterministic split and JSONL helpers for CETT v1 tasks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable


SPLIT_RATIOS = (
    ("discovery_train", 0.50),
    ("discovery_validation", 0.15),
    ("causal_validation", 0.15),
    ("final_confirmation", 0.20),
)


def assign_cett_split(state_id: int, *, seed: int) -> str:
    digest = hashlib.sha256(f"cett_v1:{seed}:{state_id}".encode("utf-8")).hexdigest()
    value = int(digest[:16], 16) / float(0xFFFFFFFFFFFFFFFF)
    cumulative = 0.0
    for name, ratio in SPLIT_RATIOS:
        cumulative += ratio
        if value < cumulative:
            return name
    return SPLIT_RATIOS[-1][0]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(materialized)
