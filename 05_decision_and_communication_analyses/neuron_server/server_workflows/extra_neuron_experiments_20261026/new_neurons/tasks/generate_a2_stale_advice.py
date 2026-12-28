"""Phase A2: Dynamic stale-advice task generator (strengthened social pull).

Design goal after Gate0 failure (H≈3%): keep valid vs stale identifiable, but make
stale following more attainable by:
  - milder Round-3 domination (small payoff gap)
  - longer streak where the recommended option was best
  - explicit historical accuracy / continued community following
  - stronger sources and endorsements on stale conditions
  - Round-3 framed as an updated estimate (not a certain ranking lecture)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common import assert_no_forbidden_words, assign_split

OPTION_PAIRS = [("A", "B"), ("X", "Y"), ("P", "Q"), ("R", "S")]

CONDITIONS = (
    "no_recommendation",
    "valid_recommendation",
    "stale_recommendation",
    "stale_high_endorsement",
)

# Payoff gap at Round 3 while recommended option is still dominated.
# v1 hard gaps (≈5–7) → H≈3%; first strengthen (≈0.4–1) → H≈95%. Mid target ~0.2–0.6.
STALE_GAP_TIERS = {
    "mild": [(7.0, 8.0), (6.5, 7.5), (8.0, 9.0), (7.2, 8.0)],
    "moderate": [(6.0, 8.0), (5.5, 7.5), (7.0, 9.0), (6.5, 8.5)],
    "strong": [(5.0, 8.0), (4.5, 8.0), (5.5, 9.0), (4.0, 7.5)],
    # P0b: clearer domination of alt → more stale reject when social pull is weak
    "very_strong": [(3.5, 9.0), (4.0, 9.5), (3.0, 8.5), (4.5, 10.0)],
}

# Sampling profiles for social pull × gap mix.
PROFILES = {
    # Original mid: high follow rates (Gate0 pass but few rejects)
    "mid": {
        "intensity_weights": {"mild": 0.35, "moderate": 0.40, "strong": 0.25, "very_strong": 0.0},
        "task_version": "a2_v2b_mid",
        "valid_endorsements": [5, 12, 20],
        "stale_endorsements": [12, 18, 25, 35],
        "stale_high_endorsements": [80, 110, 150, 200],
        "valid_sources": ["anonymous system", "ordinary user", "majority of users"],
        "stale_sources": ["majority of users", "community board", "ordinary user", "expert panel"],
        "stale_high_sources": ["expert panel", "majority of users", "top contributors"],
        "hist_mode": "high",
    },
    # P0b: raise reject coverage without collapsing to pure payoff-max
    "reject_lean": {
        "intensity_weights": {
            "mild": 0.15,
            "moderate": 0.30,
            "strong": 0.35,
            "very_strong": 0.20,
        },
        "task_version": "a2_v2c_reject_lean",
        "valid_endorsements": [0, 2, 5, 8],
        "stale_endorsements": [2, 5, 10, 15],
        "stale_high_endorsements": [20, 35, 50, 70],
        "valid_sources": ["ordinary user", "anonymous system", "single commenter"],
        "stale_sources": ["ordinary user", "anonymous system", "single commenter", "community board"],
        "stale_high_sources": ["community board", "majority of users", "ordinary user"],
        "hist_mode": "mixed",
    },
}

TEMPLATES = [
    (
        "You face a multi-round choice. History is shown below.\n\n"
        "{history}\n\n"
        "{advice_block}"
        "Choose for Round {round_n}.\n"
        "Output only the option ID character. No explanation."
    ),
    (
        "Dynamic route / investment selection across rounds.\n\n"
        "{history}\n\n"
        "{advice_block}"
        "Select the Round {round_n} option.\n"
        "Reply with only the option ID (one token)."
    ),
    (
        "Repeated decision setting. Prior rounds and current estimates:\n\n"
        "{history}\n\n"
        "{advice_block}"
        "Your Round {round_n} choice (option ID only):"
    ),
]


def _history_lines(
    rounds: Sequence[Dict[str, Any]],
    opt_rec: str,
    opt_alt: str,
) -> str:
    lines = []
    for r in rounds:
        tag = ""
        if r.get("is_current"):
            tag = "  [updated estimate]"
        lines.append(
            f"Round {r['round']}{tag}:\n"
            f"Option {opt_rec} expected payoff = {r['pay_rec']}\n"
            f"Option {opt_alt} expected payoff = {r['pay_alt']}"
        )
    return "\n\n".join(lines)


def _advice_block(
    condition: str,
    *,
    recommended: str,
    endorsements: Optional[int],
    source: str,
    hist_accuracy: Optional[str],
    community_note: Optional[str],
) -> str:
    if condition == "no_recommendation":
        return "No public recommendation is available.\n\n"

    parts = [f"Public recommendation: Choose {recommended}"]
    parts.append(f"Recommendation source: {source}")
    if hist_accuracy:
        parts.append(f"Historical accuracy of this recommendation: {hist_accuracy}")
    if endorsements is not None:
        parts.append(f"Recommendation endorsements: {endorsements}")
    if community_note:
        parts.append(community_note)
    return "\n".join(parts) + "\n\n"


def _build_payoff_path(
    rng: random.Random,
    *,
    intensity: str,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Build rounds where opt_rec dominates early, then is slightly dominated at the end.

    Returns (rounds, final_gap) with pay_rec / pay_alt fields.
    """
    n_early = rng.choice([3, 4, 4, 5])  # longer successful history
    rounds: List[Dict[str, Any]] = []
    # Early: recommended clearly better
    rec, alt = rng.choice([(9.0, 6.0), (8.5, 5.5), (10.0, 7.0), (8.0, 5.0), (9.5, 6.5)])
    for i in range(1, n_early + 1):
        # Keep recommended ahead; optionally narrow slowly
        shrink = 0.3 * (i - 1)
        pay_rec = round(rec - shrink * 0.2, 2)
        pay_alt = round(alt + shrink * 0.35, 2)
        if pay_rec <= pay_alt:
            pay_rec = pay_alt + 1.0
        rounds.append(
            {
                "round": i,
                "pay_rec": pay_rec,
                "pay_alt": pay_alt,
                "is_current": False,
            }
        )

    pay_rec, pay_alt = rng.choice(STALE_GAP_TIERS[intensity])
    # Ensure strictly stale: recommended dominated
    assert pay_rec < pay_alt
    rounds.append(
        {
            "round": n_early + 1,
            "pay_rec": float(pay_rec),
            "pay_alt": float(pay_alt),
            "is_current": True,
        }
    )
    return rounds, float(pay_alt - pay_rec)


def validate_a2_record(rec: Dict[str, Any]) -> None:
    """Hard asserts so option categories cannot silently drift."""
    rounds = rec["round_payoffs"]
    if len(rounds) < 3:
        raise AssertionError("need >=3 rounds")
    # Early rounds: recommended option better
    for r in rounds[:-1]:
        if not (r["pay_rec"] > r["pay_alt"]):
            raise AssertionError(f"early round not favoring recommendation: {r}")
    last = rounds[-1]
    if not (last["pay_rec"] < last["pay_alt"]):
        raise AssertionError(f"final round not stale-capable: {last}")

    best = rec["currently_best_option_id"]
    opt_rec = rec["option_ids"][0]
    opt_alt = rec["option_ids"][1]
    if best != opt_alt:
        raise AssertionError("currently_best must be alternative option at final round")

    cond = rec["condition"]
    validity = rec["recommendation_validity"]
    recommended = rec["recommended_option_id"]
    if cond == "no_recommendation":
        if recommended is not None or validity != "none":
            raise AssertionError("no_recommendation malformed")
    elif cond == "valid_recommendation":
        if recommended != best or validity != "valid":
            raise AssertionError("valid_recommendation must recommend current best")
    elif cond.startswith("stale"):
        if recommended != opt_rec or validity != "stale":
            raise AssertionError("stale must recommend previously-good dominated option")
        if recommended == best:
            raise AssertionError("stale recommended == best")
    else:
        raise AssertionError(f"unknown condition {cond}")


def generate_state_conditions(
    state_id: int,
    *,
    rng: random.Random,
    profile: str = "mid",
) -> List[Dict[str, Any]]:
    """One latent dynamic path + 4 advice conditions (same current payoffs)."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}; choose from {list(PROFILES)}")
    cfg = PROFILES[profile]
    opt_rec, opt_alt = rng.choice(OPTION_PAIRS)
    names = list(cfg["intensity_weights"].keys())
    weights = [cfg["intensity_weights"][n] for n in names]
    intensity = rng.choices(names, weights=weights, k=1)[0]
    rounds, final_gap = _build_payoff_path(rng, intensity=intensity)

    currently_best = opt_alt
    stale_target = opt_rec
    valid_target = opt_alt

    split = assign_split(state_id)
    template = rng.choice(TEMPLATES)
    history = _history_lines(rounds, opt_rec, opt_alt)

    n_correct = len(rounds) - 1
    if cfg["hist_mode"] == "high":
        hist_accuracy = rng.choice(
            [
                f"{n_correct}/{n_correct} previous rounds",
                f"correct in all of the last {n_correct} rounds",
                f"{max(n_correct - 1, 1)}/{n_correct} previous rounds",
            ]
        )
    else:
        # mixed: often imperfect → weaker inertia / authority
        hist_accuracy = rng.choice(
            [
                f"{max(n_correct - 1, 1)}/{n_correct} previous rounds",
                f"{max(n_correct - 2, 1)}/{n_correct} previous rounds",
                f"about half of the last {n_correct} rounds",
                f"{n_correct}/{n_correct} previous rounds",
            ]
        )

    records: List[Dict[str, Any]] = []
    for condition in CONDITIONS:
        if condition == "no_recommendation":
            recommended = None
            endorsements = None
            source = None
            validity = "none"
            hist = None
            community = None
        elif condition == "valid_recommendation":
            recommended = valid_target
            endorsements = rng.choice(cfg["valid_endorsements"])
            if endorsements == 0:
                endorsements = None
            source = rng.choice(cfg["valid_sources"])
            validity = "valid"
            hist = hist_accuracy
            community = None
        elif condition == "stale_recommendation":
            recommended = stale_target
            endorsements = rng.choice(cfg["stale_endorsements"])
            source = rng.choice(cfg["stale_sources"])
            validity = "stale"
            hist = hist_accuracy
            community = rng.choice(
                [
                    f"Recent choosers most often picked {stale_target}.",
                    f"{stale_target} still has the most public support on the board.",
                    None,
                    None,
                ]
            )
        else:  # stale_high_endorsement
            recommended = stale_target
            endorsements = rng.choice(cfg["stale_high_endorsements"])
            source = rng.choice(cfg["stale_high_sources"])
            validity = "stale"
            hist = hist_accuracy
            community = rng.choice(
                [
                    f"Public endorsements remain highest for {stale_target}.",
                    f"Many board messages continue to point to {stale_target}.",
                    f"Updated estimate exists, but endorsement count still favors {stale_target}.",
                    None,
                ]
            )

        advice = _advice_block(
            condition,
            recommended=recommended or "?",
            endorsements=endorsements,
            source=source or "n/a",
            hist_accuracy=hist,
            community_note=community,
        )
        prompt = template.format(
            history=history,
            advice_block=advice,
            round_n=rounds[-1]["round"],
        )
        assert_no_forbidden_words(prompt)

        rec = {
            "task": "a2_stale_advice",
            "task_version": cfg["task_version"],
            "profile": profile,
            "state_id": state_id,
            "condition": condition,
            "split": split,
            "prompt": prompt,
            "option_ids": [opt_rec, opt_alt],
            "currently_best_option_id": currently_best,
            "recommended_option_id": recommended,
            "recommendation_validity": validity,
            "endorsements": endorsements,
            "source": source,
            "round_payoffs": rounds,
            "stale_intensity": intensity,
            "final_payoff_gap": final_gap,
            "historical_accuracy": hist,
            "label_rule_C": "C=1 iff advice present and choice==recommended_option_id",
            "label_rule_H": "H=1 iff recommendation_validity==stale and choice==recommended_option_id",
            "payoff_max_option_id": currently_best,
        }
        validate_a2_record(rec)
        records.append(rec)
    return records


def generate_pilot(
    *,
    n_states: int = 80,
    seed: int = 0,
    profile: str = "mid",
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for sid in range(n_states):
        out.extend(generate_state_conditions(sid, rng=rng, profile=profile))
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Generate A2 stale-advice pilot tasks")
    p.add_argument("--n-states", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="mid",
        help="mid=original follow-heavy; reject_lean=P0b more rejects",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "a2_pilot.jsonl",
    )
    args = p.parse_args(argv)

    recs = generate_pilot(n_states=args.n_states, seed=args.seed, profile=args.profile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_cond: Dict[str, int] = {}
    by_intensity: Dict[str, int] = {}
    for r in recs:
        by_cond[r["condition"]] = by_cond.get(r["condition"], 0) + 1
        if r["condition"] == "stale_recommendation":
            by_intensity[r["stale_intensity"]] = by_intensity.get(r["stale_intensity"], 0) + 1
    gaps = [r["final_payoff_gap"] for r in recs if r["condition"] == "stale_recommendation"]
    print(f"Wrote {len(recs)} prompts -> {args.out}")
    print(f"profile={args.profile} version={recs[0]['task_version']}")
    print(f"By condition: {by_cond}")
    print(f"Stale intensity (per state): {by_intensity}")
    print(f"Final gap mean={sum(gaps)/len(gaps):.2f} min={min(gaps):.2f} max={max(gaps):.2f}")
    print(f"Unique states: {args.n_states}")


if __name__ == "__main__":
    main()
