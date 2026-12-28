#!/usr/bin/env python3
"""A2 CETT v1e: counterbalance response order and widen private costs."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from cett_common import write_jsonl
from generate_a2_cett_states_v1c import generate


OLD_ENDING = "exactly one character: A or B."


def generate_v1e(n_states: int, seed: int) -> list[dict]:
    rows = generate(
        n_states,
        seed,
        private_cost_choices=(5, 10, 20, 40, 80, 160, 320, 640),
        task_version="a2_cett_v1e",
        template_family="a2_v1e_response_order",
    )
    by_state = {}
    strata = defaultdict(list)
    for row in rows:
        by_state.setdefault(row["state_id"], []).append(row)
    for state_id, group in by_state.items():
        row = group[0]
        key = (
            row["currently_best_option_id"],
            "".join(row["presentation_order"]),
            "".join(row["history_order"]),
        )
        strata[key].append(state_id)

    rng = random.Random(seed + 1)
    response_orders = {}
    for state_ids in strata.values():
        rng.shuffle(state_ids)
        for index, state_id in enumerate(state_ids):
            response_orders[state_id] = "AB" if index % 2 == 0 else "BA"

    for state_id, group in by_state.items():
        response_order = response_orders[state_id]
        replacement = f"exactly one character: {response_order[0]} or {response_order[1]}."
        for row in group:
            if OLD_ENDING not in row["prompt"]:
                raise ValueError("expected response-order marker in prompt")
            row["prompt"] = row["prompt"].replace(OLD_ENDING, replacement)
            row["response_order"] = list(response_order)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--out", type=Path, default=Path("cett_v1e/data/a2_boundary_pool.jsonl"))
    args = parser.parse_args()
    rows = generate_v1e(args.n_states, args.seed)
    write_jsonl(args.out, rows)
    states = {row["state_id"]: row for row in rows}
    print(json.dumps({
        "records": len(rows),
        "states": len(states),
        "response_order": Counter("".join(row["response_order"]) for row in states.values()),
        "joint_factor_counts": Counter(
            "|".join((
                row["currently_best_option_id"],
                "".join(row["presentation_order"]),
                "".join(row["history_order"]),
                "".join(row["response_order"]),
            ))
            for row in states.values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
