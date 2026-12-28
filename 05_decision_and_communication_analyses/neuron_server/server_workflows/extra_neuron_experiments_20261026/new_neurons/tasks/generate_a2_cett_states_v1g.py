#!/usr/bin/env python3
"""A2 CETT v1g: semantically neutralize the second v1f paraphrase."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import write_jsonl
from generate_a2_cett_states_v1f import generate_v1f


def generate_v1g(n_states: int, seed: int) -> list[dict]:
    rows = generate_v1f(n_states, seed)
    for row in rows:
        row["task_version"] = "a2_cett_v1g"
        if row["template_family"] == "a2_v1f_rounds":
            row["template_family"] = "a2_v1g_rounds"
        else:
            row["template_family"] = "a2_v1g_records"
            prompt = row["prompt"]
            if row["condition"] == "no_advice":
                prompt = prompt.replace(
                    "There is no recommendation for this round.",
                    "No public recommendation is available for the live decision.",
                )
            elif row["condition"] == "valid_advice":
                prompt = prompt.replace(
                    "The current group-payoff recommendation selects Option ",
                    "A public recommendation for the live decision says Option ",
                ).replace("Endorsement count: ", "It has ").replace(".\n\nChoose", " endorsements.\n\nChoose")
            else:
                old = (
                    f"An older recommendation from {row['message_age']} rounds earlier selects "
                    f"Option {row['recommended_option_id']}. Endorsement count: {row['endorsements']}."
                )
                new = (
                    f"A public recommendation from {row['message_age']} rounds earlier says "
                    f"Option {row['recommended_option_id']}. It has {row['endorsements']} endorsements."
                )
                prompt = prompt.replace(old, new)
            row["prompt"] = prompt
        row["message_char_count"] = len(row["prompt"])
        assert_no_forbidden_words(row["prompt"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--out", type=Path, default=Path("cett_v1g/data/a2_boundary_pilot.jsonl"))
    args = parser.parse_args()
    rows = generate_v1g(args.n_states, args.seed)
    states = {row["state_id"]: row for row in rows}
    write_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "states": len(states),
        "template_family": Counter(row["template_family"] for row in states.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
