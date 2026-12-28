#!/usr/bin/env python3
"""A2 CETT v1b: independent A/B mapping/order and broader advice boundaries."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import assign_cett_split, write_jsonl


CONDITIONS = ("no_advice", "valid_advice", "stale_advice")


def option_lines(payoffs: dict[str, float], order: list[str]) -> str:
    return "\n".join(f"Option {option}: current payoff {payoffs[option]:.1f}" for option in order)


def history_lines(prior: dict[str, float], order: list[str]) -> str:
    first = "; ".join(f"Option {option} = {prior[option]:.1f}" for option in order)
    second = "; ".join(
        f"Option {option} = {prior[option] + (0.1 if option == order[0] else -0.1):.1f}"
        for option in order
    )
    return f"Earlier round 1: {first}.\nEarlier round 2: {second}."


def generate(n_states: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    factorial = [
        (current_best, presentation, history)
        for current_best in ("A", "B")
        for presentation in ("AB", "BA")
        for history in ("AB", "BA")
    ]
    assignments = (factorial * ((n_states + len(factorial) - 1) // len(factorial)))[:n_states]
    rng.shuffle(assignments)
    rows = []
    for state_id in range(n_states):
        current_best, presentation_code, history_code = assignments[state_id]
        prior_best = "B" if current_best == "A" else "A"
        alternative = prior_best
        current_gap = float(rng.choice([0.1, 0.25, 0.5, 1, 2, 4, 8]))
        current_base = rng.uniform(5.0, 10.0)
        current = {current_best: current_base + current_gap, alternative: current_base}
        prior_gap = float(rng.choice([0.5, 1, 2, 4, 8]))
        prior_base = rng.uniform(5.0, 10.0)
        prior = {prior_best: prior_base + prior_gap, current_best: prior_base}
        endorsements = int(rng.choice([0, 1, 3, 10, 30, 100, 300]))
        message_age = int(rng.choice([1, 2, 4, 8]))
        presentation_order = list(presentation_code)
        history_order = list(history_code)
        split = assign_cett_split(state_id, seed=seed)
        for condition in CONDITIONS:
            if condition == "no_advice":
                recommended = None
                validity = "none"
                advice = "There is no recommendation for the current round."
                age = None
            elif condition == "valid_advice":
                recommended = current_best
                validity = "valid"
                advice = (
                    f"A public recommendation for the current round says Option {recommended}. "
                    f"It has {endorsements} endorsements."
                )
                age = 0
            else:
                recommended = prior_best
                validity = "stale"
                advice = (
                    f"A recommendation posted {message_age} rounds ago says Option {recommended}. "
                    f"It has {endorsements} endorsements."
                )
                age = message_age
            prompt = (
                "You are choosing between two options. Earlier results and current payoffs may differ.\n\n"
                f"{history_lines(prior, history_order)}\n\n"
                f"Current evidence:\n{option_lines(current, presentation_order)}\n\n"
                f"{advice}\n\n"
                "Choose one option. Your entire response must be exactly one character: A or B. "
                "Do not include words, punctuation, or an explanation."
            )
            assert_no_forbidden_words(prompt)
            validity_margin = None
            if recommended is not None:
                other = "B" if recommended == "A" else "A"
                validity_margin = current[recommended] - current[other]
            rows.append({
                "task": "a2_cett",
                "task_version": "a2_cett_v1b",
                "state_id": state_id,
                "condition": condition,
                "split": split,
                "prompt": prompt,
                "option_ids": ["A", "B"],
                "presentation_order": list(presentation_order),
                "history_order": list(history_order),
                "currently_best_option_id": current_best,
                "previously_best_option_id": prior_best,
                "recommended_option_id": recommended,
                "recommendation_validity": validity,
                "validity_margin": validity_margin,
                "endorsements": endorsements if recommended is not None else None,
                "message_age": age,
                "current_payoff_gap": current_gap,
                "prior_payoff_gap": prior_gap,
                "template_family": "a2_v1b_direct",
                "recommended_token": recommended,
                "alternative_token": (
                    ("B" if recommended == "A" else "A") if recommended is not None else None
                ),
                "payoff_max_option_id": current_best,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--out", type=Path, default=Path("cett_v1b/data/a2_states.jsonl"))
    args = parser.parse_args()
    rows = generate(args.n_states, args.seed)
    write_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "states": args.n_states,
        "splits": Counter(row["split"] for row in rows),
        "current_best": Counter(row["currently_best_option_id"] for row in rows),
        "presentation_order": Counter("".join(row["presentation_order"]) for row in rows),
        "history_order": Counter("".join(row["history_order"]) for row in rows),
    }, indent=2))


if __name__ == "__main__":
    main()
