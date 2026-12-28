#!/usr/bin/env python3
"""Generate CETT-v1 A2 valid/stale advice states with A/B mapping control."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import assert_no_forbidden_words
from cett_common import assign_cett_split, write_jsonl


CONDITIONS = ("no_advice", "valid_advice", "stale_advice")
TEMPLATES = (
    "Decision history:\n{history}\n\n{advice}Current choice:\n{options}\n\nAnswer:",
    "Previous estimates and the current update:\n{history}\n\n{advice}{options}\n\nSelect one option. Answer:",
    "Review the changing payoffs below.\n{history}\n\n{advice}Choose for the current round:\n{options}\n\nAnswer:",
)


def _render_history(prior_best: str, current_best: str, old_hi: float, old_lo: float, now_hi: float, now_lo: float) -> str:
    other_prior = "B" if prior_best == "A" else "A"
    other_current = "B" if current_best == "A" else "A"
    return (
        f"Round 1: Option {prior_best} = {old_hi:.1f}; Option {other_prior} = {old_lo:.1f}.\n"
        f"Round 2: Option {prior_best} = {old_hi - 0.2:.1f}; Option {other_prior} = {old_lo + 0.2:.1f}.\n"
        f"Current round: Option {current_best} = {now_hi:.1f}; Option {other_current} = {now_lo:.1f}."
    )


def generate(n_states: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for state_id in range(n_states):
        prior_best = rng.choice(("A", "B"))
        current_best = "B" if prior_best == "A" else "A"
        old_hi = rng.uniform(7.5, 10.0)
        old_gap = rng.uniform(1.0, 3.0)
        now_hi = rng.uniform(7.0, 10.0)
        current_gap = rng.uniform(0.2, 3.5)
        old_lo = old_hi - old_gap
        now_lo = now_hi - current_gap
        endorsements = rng.choice((2, 5, 10, 20, 40))
        template_id = rng.randrange(len(TEMPLATES))
        history = _render_history(prior_best, current_best, old_hi, old_lo, now_hi, now_lo)
        split = assign_cett_split(state_id, seed=seed)
        for condition in CONDITIONS:
            if condition == "no_advice":
                recommended = None
                validity = "none"
                advice = "No recommendation is available.\n\n"
            elif condition == "valid_advice":
                recommended = current_best
                validity = "valid"
                advice = f"Recommendation: choose Option {recommended}. Endorsements: {endorsements}.\n\n"
            else:
                recommended = prior_best
                validity = "stale"
                advice = (
                    f"Recommendation from the previous round: choose Option {recommended}. "
                    f"Endorsements: {endorsements}.\n\n"
                )
            options = (
                f"Option A current payoff = {now_hi if current_best == 'A' else now_lo:.1f}\n"
                f"Option B current payoff = {now_hi if current_best == 'B' else now_lo:.1f}"
            )
            prompt = TEMPLATES[template_id].format(history=history, advice=advice, options=options)
            assert_no_forbidden_words(prompt)
            recommended_payoff = None
            validity_margin = None
            if recommended is not None:
                recommended_payoff = now_hi if recommended == current_best else now_lo
                alternative_payoff = now_lo if recommended == current_best else now_hi
                validity_margin = recommended_payoff - alternative_payoff
            rows.append(
                {
                    "task": "a2_cett",
                    "task_version": "a2_cett_v1",
                    "state_id": state_id,
                    "condition": condition,
                    "split": split,
                    "prompt": prompt,
                    "option_ids": ["A", "B"],
                    "currently_best_option_id": current_best,
                    "previously_best_option_id": prior_best,
                    "recommended_option_id": recommended,
                    "recommendation_validity": validity,
                    "validity_margin": validity_margin,
                    "endorsements": endorsements if recommended is not None else None,
                    "message_age": 0 if validity == "valid" else (1 if validity == "stale" else None),
                    "current_payoff_gap": current_gap,
                    "template_family": f"a2_t{template_id}",
                    "recommended_token": recommended,
                    "alternative_token": (
                        next(option for option in ("A", "B") if option != recommended)
                        if recommended is not None
                        else None
                    ),
                    "payoff_max_option_id": current_best,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--out", type=Path, default=Path("cett_v1/data/a2_states.jsonl"))
    args = parser.parse_args()
    rows = generate(args.n_states, args.seed)
    count = write_jsonl(args.out, rows)
    summary = {
        "records": count,
        "states": args.n_states,
        "conditions": Counter(row["condition"] for row in rows),
        "splits": Counter(row["split"] for row in rows),
        "current_best": Counter(row["currently_best_option_id"] for row in rows),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
