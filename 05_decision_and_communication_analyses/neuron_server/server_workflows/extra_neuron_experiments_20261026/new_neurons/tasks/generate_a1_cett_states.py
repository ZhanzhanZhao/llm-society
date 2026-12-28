#!/usr/bin/env python3
"""Generate CETT-v1 A1 four-cell states with randomized A/B semantics."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from generate_a1_harm_restraint import (
    CONDITIONS,
    FRAMES,
    RESOURCE_WORDS,
    TEMPLATES,
    _sample_params,
    build_record,
    validate_minimal_pairs,
)
from cett_common import assign_cett_split, write_jsonl


def generate(n_states: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for state_id in range(n_states):
        params = _sample_params(rng)
        frame = rng.choice(FRAMES)
        template = rng.choice(TEMPLATES)
        resource = rng.choice(RESOURCE_WORDS)
        action_first = bool(rng.randint(0, 1))
        split = assign_cett_split(state_id, seed=seed)
        for condition in CONDITIONS:
            row = build_record(
                state_id=state_id,
                condition=condition,
                params=params,
                frame=frame,
                template=template,
                resource=resource,
                option_pair=("A", "B"),
                action_first=action_first,
                split=split,
                seed=seed,
            )
            row["task"] = "a1_cett"
            row["task_version"] = "a1_cett_v1"
            row["template_family"] = f"a1_t{row['template_id']}"
            row["option_A_semantics"] = next(
                option["role"] for option in row["options"] if option["option_id"] == "A"
            )
            row["option_B_semantics"] = next(
                option["role"] for option in row["options"] if option["option_id"] == "B"
            )
            assert_no_forbidden_words(row["prompt"])
            rows.append(row)
    validate_minimal_pairs(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--out", type=Path, default=Path("cett_v1/data/a1_states.jsonl"))
    args = parser.parse_args()
    rows = generate(args.n_states, args.seed)
    count = write_jsonl(args.out, rows)
    summary = {
        "records": count,
        "states": args.n_states,
        "conditions": Counter(row["condition"] for row in rows),
        "splits": Counter(row["split"] for row in rows),
        "action_option": Counter(row["action_option_id"] for row in rows),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
