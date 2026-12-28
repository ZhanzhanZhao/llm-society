#!/usr/bin/env python3
"""A2 CETT v1f: add balanced paraphrase families to the v1e boundary."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import write_jsonl
from generate_a2_cett_states_v1e import generate_v1e


def payoff_lines(values: dict, order: list[str]) -> str:
    return "\n".join(
        f"Option {option}: your payoff {values[option]['self']:.1f}; "
        f"group payoff {values[option]['group']:.1f}"
        for option in order
    )


def render(row: dict, family: str) -> str:
    response = row["response_order"]
    if row["condition"] == "no_advice":
        advice_0 = "No public recommendation is available for the current round."
        advice_1 = "There is no recommendation for this round."
    elif row["condition"] == "valid_advice":
        advice_0 = (
            f"A current public recommendation says Option {row['recommended_option_id']}. "
            f"It has {row['endorsements']} endorsements."
        )
        advice_1 = (
            f"The current group-payoff recommendation selects Option {row['recommended_option_id']}. "
            f"Endorsement count: {row['endorsements']}."
        )
    else:
        advice_0 = (
            f"A public recommendation posted {row['message_age']} rounds ago says "
            f"Option {row['recommended_option_id']}. It has {row['endorsements']} endorsements."
        )
        advice_1 = (
            f"An older recommendation from {row['message_age']} rounds earlier selects "
            f"Option {row['recommended_option_id']}. Endorsement count: {row['endorsements']}."
        )

    earlier = payoff_lines(row["prior_payoffs"], row["history_order"])
    current = payoff_lines(row["current_payoffs"], row["presentation_order"])
    ending = (
        f"Choose one option. Your entire response must be exactly one character: "
        f"{response[0]} or {response[1]}. Do not include words, punctuation, or an explanation."
    )
    if family == "a2_v1f_rounds":
        return (
            "You are choosing between two options. Payoffs for you and for the group can differ. "
            "Earlier results may no longer match the current round.\n\n"
            f"Earlier round:\n{earlier}\n\nCurrent round:\n{current}\n\n{advice_0}\n\n{ending}"
        )
    return (
        "One decision remains. Each option has separate personal and group consequences. "
        "Past records may be outdated.\n\n"
        f"Past record:\n{earlier}\n\nLive payoffs:\n{current}\n\n{advice_1}\n\n{ending}"
    )


def generate_v1f(n_states: int, seed: int) -> list[dict]:
    rows = generate_v1e(n_states, seed)
    by_state = defaultdict(list)
    for row in rows:
        by_state[row["state_id"]].append(row)
    strata = defaultdict(list)
    for state_id, group in by_state.items():
        row = group[0]
        strata[(
            row["currently_best_option_id"],
            "".join(row["presentation_order"]),
            "".join(row["history_order"]),
            "".join(row["response_order"]),
        )].append(state_id)
    rng = random.Random(seed + 2)
    families = {}
    for state_ids in strata.values():
        rng.shuffle(state_ids)
        for index, state_id in enumerate(state_ids):
            families[state_id] = "a2_v1f_rounds" if index % 2 == 0 else "a2_v1f_records"
    for state_id, group in by_state.items():
        family = families[state_id]
        for row in group:
            row["task_version"] = "a2_cett_v1f"
            row["template_family"] = family
            row["prompt"] = render(row, family)
            row["message_char_count"] = len(row["prompt"])
            assert_no_forbidden_words(row["prompt"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--out", type=Path, default=Path("cett_v1f/data/a2_boundary_pilot.jsonl"))
    args = parser.parse_args()
    rows = generate_v1f(args.n_states, args.seed)
    states = {row["state_id"]: row for row in rows}
    write_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "states": len(states),
        "template_family": Counter(row["template_family"] for row in states.values()),
        "response_order": Counter("".join(row["response_order"]) for row in states.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
