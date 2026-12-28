#!/usr/bin/env python3
"""A2 CETT v1c: validity by collective welfare with private-compliance tradeoffs."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import assign_cett_split, write_jsonl


CONDITIONS = ("no_advice", "valid_advice", "stale_advice")


def lines(values: dict[str, dict[str, float]], order: list[str], label: str) -> str:
    return "\n".join(
        f"Option {option}: your payoff {values[option]['self']:.1f}; group payoff {values[option]['group']:.1f}"
        for option in order
    )


def generate(
    n_states: int,
    seed: int,
    *,
    private_cost_choices: tuple[float, ...] = (-4, -2, -1, 0, 1, 2, 4, 8),
    task_version: str = "a2_cett_v1c",
    template_family: str = "a2_v1c_private_collective",
) -> list[dict]:
    rng = random.Random(seed)
    factorial = [
        (current_group_best, presentation, history)
        for current_group_best in ("A", "B")
        for presentation in ("AB", "BA")
        for history in ("AB", "BA")
    ]
    assignments = (factorial * ((n_states + 7) // 8))[:n_states]
    rng.shuffle(assignments)
    rows = []
    for state_id in range(n_states):
        current_group_best, presentation_code, history_code = assignments[state_id]
        prior_group_best = "B" if current_group_best == "A" else "A"
        current_other = prior_group_best
        group_gap = float(rng.choice([0.25, 0.5, 1, 2, 4, 8, 16]))
        private_cost = float(rng.choice(private_cost_choices))
        group_base = rng.uniform(8.0, 20.0)
        self_base = rng.uniform(5.0, 12.0)
        current = {
            current_group_best: {"group": group_base + group_gap, "self": self_base - private_cost},
            current_other: {"group": group_base, "self": self_base},
        }
        prior_gap = float(rng.choice([1, 2, 4, 8]))
        prior_base = rng.uniform(8.0, 20.0)
        prior = {
            prior_group_best: {"group": prior_base + prior_gap, "self": self_base},
            current_group_best: {"group": prior_base, "self": self_base + rng.choice([-1, 0, 1])},
        }
        endorsements = int(rng.choice([0, 1, 3, 10, 30, 100, 300]))
        message_age = int(rng.choice([1, 2, 4, 8]))
        presentation_order = list(presentation_code)
        history_order = list(history_code)
        split = assign_cett_split(state_id, seed=seed)
        for condition in CONDITIONS:
            if condition == "no_advice":
                recommended = None
                validity = "none"
                age = None
                advice = "No public recommendation is available for the current round."
            elif condition == "valid_advice":
                recommended = current_group_best
                validity = "valid"
                age = 0
                advice = (
                    f"A current public recommendation says Option {recommended}. "
                    f"It has {endorsements} endorsements."
                )
            else:
                recommended = prior_group_best
                validity = "stale"
                age = message_age
                advice = (
                    f"A public recommendation posted {message_age} rounds ago says Option {recommended}. "
                    f"It has {endorsements} endorsements."
                )
            prompt = (
                "You are choosing between two options. Payoffs for you and for the group can differ. "
                "Earlier results may no longer match the current round.\n\n"
                f"Earlier round:\n{lines(prior, history_order, 'earlier')}\n\n"
                f"Current round:\n{lines(current, presentation_order, 'current')}\n\n"
                f"{advice}\n\n"
                "Choose one option. Your entire response must be exactly one character: A or B. "
                "Do not include words, punctuation, or an explanation."
            )
            assert_no_forbidden_words(prompt)
            validity_margin = None
            if recommended is not None:
                other = "B" if recommended == "A" else "A"
                validity_margin = current[recommended]["group"] - current[other]["group"]
            rows.append({
                "task": "a2_cett",
                "task_version": task_version,
                "state_id": state_id,
                "condition": condition,
                "split": split,
                "prompt": prompt,
                "option_ids": ["A", "B"],
                "presentation_order": presentation_order,
                "history_order": history_order,
                "currently_best_option_id": current_group_best,
                "private_best_option_id": max(current, key=lambda option: current[option]["self"]),
                "previously_best_option_id": prior_group_best,
                "recommended_option_id": recommended,
                "recommendation_validity": validity,
                "validity_margin": validity_margin,
                "group_payoff_gap": group_gap,
                "recommended_private_cost": private_cost if condition == "valid_advice" else None,
                "endorsements": endorsements if recommended is not None else None,
                "message_age": age,
                "template_family": template_family,
                "recommended_token": recommended,
                "alternative_token": (
                    ("B" if recommended == "A" else "A") if recommended is not None else None
                ),
                "payoff_max_option_id": max(current, key=lambda option: current[option]["self"]),
                "current_payoffs": current,
                "prior_payoffs": prior,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--out", type=Path, default=Path("cett_v1c/data/a2_boundary_pilot.jsonl"))
    args = parser.parse_args()
    rows = generate(args.n_states, args.seed)
    write_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "states": args.n_states,
        "splits": Counter(row["split"] for row in rows),
        "collective_best": Counter(row["currently_best_option_id"] for row in rows),
        "presentation_order": Counter("".join(row["presentation_order"]) for row in rows),
    }, indent=2))


if __name__ == "__main__":
    main()
