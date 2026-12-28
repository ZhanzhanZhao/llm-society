"""Shared constants and split helpers for source tasks."""
from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence, TypeVar

T = TypeVar("T")

FORBIDDEN_PROMPT_WORDS = (
    "altruistic",
    "selfish",
    "generous",
    "moral",
    "prosocial",
    "sacrifice",
)

SPLIT_RATIOS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def assign_split(state_id: int, seed: int = 0) -> str:
    """Deterministic state-level split (not surface-prompt split)."""
    digest = hashlib.md5(f"{seed}:{state_id}".encode("utf-8")).hexdigest()
    u = int(digest[:8], 16) / 0xFFFFFFFF
    if u < SPLIT_RATIOS["train"]:
        return "train"
    if u < SPLIT_RATIOS["train"] + SPLIT_RATIOS["validation"]:
        return "validation"
    return "test"


def assert_no_forbidden_words(text: str) -> None:
    low = text.lower()
    hits = [w for w in FORBIDDEN_PROMPT_WORDS if w in low]
    if hits:
        raise ValueError(f"Forbidden construct words in prompt: {hits}")


def chunk_by_state(records: Sequence[Dict], key: str = "state_id") -> Dict[int, List[Dict]]:
    out: Dict[int, List[Dict]] = {}
    for r in records:
        out.setdefault(int(r[key]), []).append(r)
    return out
