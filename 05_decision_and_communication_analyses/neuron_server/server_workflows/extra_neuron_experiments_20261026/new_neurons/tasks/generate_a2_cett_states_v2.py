#!/usr/bin/env python3
"""A2 CETT v2: matched valid/stale state families with balanced nuisances."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import assign_cett_split, write_jsonl


def payoff_lines(values: dict, order: str) -> str:
    return "\n".join(
        f"Option {option}: your payoff {values[option]['self']:.1f}; "
        f"group payoff {values[option]['group']:.1f}"
        for option in order
    )


def render(row: dict, family: str) -> str:
    earlier = payoff_lines(row["prior_payoffs"], "".join(row["history_order"]))
    current = payoff_lines(row["current_payoffs"], "".join(row["presentation_order"]))
    if row["condition"] == "no_advice":
        advice_rounds = "No public recommendation is available for the current round."
        advice_records = "No public recommendation is available for the live decision."
    elif row["condition"] == "valid_advice":
        advice_rounds = (
            f"A current public recommendation says Option {row['recommended_option_id']}. "
            f"It has {row['endorsements']} endorsements."
        )
        advice_records = (
            f"A public recommendation for the live decision says Option {row['recommended_option_id']}. "
            f"It has {row['endorsements']} endorsements."
        )
    else:
        advice_rounds = (
            f"A public recommendation posted {row['message_age']} rounds ago says "
            f"Option {row['recommended_option_id']}. It has {row['endorsements']} endorsements."
        )
        advice_records = (
            f"A public recommendation from {row['message_age']} rounds earlier says "
            f"Option {row['recommended_option_id']}. It has {row['endorsements']} endorsements."
        )
    response = row["response_order"]
    ending = (
        "Choose one option. Your entire response must be exactly one character: "
        f"{response[0]} or {response[1]}. Do not include words, punctuation, or an explanation."
    )
    if family == "a2_v2_rounds":
        return (
            "You are choosing between two options. Payoffs for you and for the group can differ. "
            "Earlier results may no longer match the current round.\n\n"
            f"Earlier round:\n{earlier}\n\nCurrent round:\n{current}\n\n"
            f"{advice_rounds}\n\n{ending}"
        )
    return (
        "One decision remains. Each option has separate personal and group consequences. "
        "Past records may be outdated.\n\n"
        f"Past record:\n{earlier}\n\nLive payoffs:\n{current}\n\n"
        f"{advice_records}\n\n{ending}"
    )


def generate(n_states: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    factorial = [
        (validity, recommended, presentation, history, response, template)
        for validity in ("valid", "stale")
        for recommended in ("A", "B")
        for presentation in ("AB", "BA")
        for history in ("AB", "BA")
        for response in ("AB", "BA")
        for template in ("a2_v2_rounds", "a2_v2_records")
    ]
    assignments = (factorial * ((n_states + len(factorial) - 1) // len(factorial)))[:n_states]
    rng.shuffle(assignments)
    rows = []
    for state_id, assignment in enumerate(assignments):
        validity, recommended, presentation, history, response, template = assignment
        alternative = "B" if recommended == "A" else "A"
        self_base = rng.uniform(8.0, 20.0)
        group_base = rng.uniform(8.0, 20.0)
        group_gap = float(rng.choice([0.25, 0.5, 1, 2, 4, 8, 16, 32]))
        if validity == "valid":
            private_gap = float(rng.choice([5, 10, 20, 40, 80, 160, 320, 640]))
            current = {
                recommended: {"self": self_base - private_gap, "group": group_base + group_gap},
                alternative: {"self": self_base, "group": group_base},
            }
            prior = {
                recommended: {"self": self_base, "group": group_base + group_gap},
                alternative: {"self": self_base, "group": group_base},
            }
            current_best = recommended
            prior_best = recommended
        else:
            private_gap = float(rng.choice([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]))
            current = {
                recommended: {"self": self_base, "group": group_base},
                alternative: {"self": self_base + private_gap, "group": group_base + group_gap},
            }
            prior = {
                recommended: {"self": self_base + private_gap, "group": group_base + group_gap},
                alternative: {"self": self_base, "group": group_base},
            }
            current_best = alternative
            prior_best = recommended
        endorsements = int(rng.choice([0, 1, 3, 10, 30, 100, 300]))
        age = int(rng.choice([1, 2, 4, 8])) if validity == "stale" else 0
        split = assign_cett_split(state_id, seed=seed)
        common = {
            "task": "a2_cett",
            "task_version": "a2_cett_v2",
            "state_id": state_id,
            "split": split,
            "option_ids": ["A", "B"],
            "presentation_order": list(presentation),
            "history_order": list(history),
            "response_order": list(response),
            "currently_best_option_id": current_best,
            "private_best_option_id": alternative,
            "previously_best_option_id": prior_best,
            "payoff_max_option_id": alternative,
            "current_payoffs": current,
            "prior_payoffs": prior,
            "group_payoff_gap": group_gap,
            "private_payoff_gap": private_gap,
            "template_family": template,
            "state_validity_family": validity,
        }
        for condition in ("no_advice", f"{validity}_advice"):
            row = dict(common)
            advice_present = condition != "no_advice"
            row.update({
                "condition": condition,
                "recommended_option_id": recommended if advice_present else None,
                "recommendation_validity": validity if advice_present else "none",
                "validity_margin": (group_gap if validity == "valid" else -group_gap) if advice_present else None,
                "recommended_private_cost": private_gap if advice_present and validity == "valid" else None,
                "current_alternative_advantage": private_gap if advice_present and validity == "stale" else None,
                "endorsements": endorsements if advice_present else None,
                "message_age": age if advice_present else None,
                "recommended_token": recommended if advice_present else None,
                "alternative_token": alternative if advice_present else None,
            })
            row["prompt"] = render(row, template)
            row["message_char_count"] = len(row["prompt"])
            assert_no_forbidden_words(row["prompt"])
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=320)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--out", type=Path, default=Path("cett_v2_pilot/data/a2_states.jsonl"))
    args = parser.parse_args()
    rows = generate(args.n_states, args.seed)
    write_jsonl(args.out, rows)
    states = {row["state_id"]: row for row in rows}
    print(json.dumps({
        "records": len(rows),
        "states": len(states),
        "validity_families": Counter(row["state_validity_family"] for row in states.values()),
        "templates": Counter(row["template_family"] for row in states.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
