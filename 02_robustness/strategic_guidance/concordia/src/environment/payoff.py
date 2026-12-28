"""Deterministic payoffs copied from the verified NHB decision tools.

Model text never updates these numbers. A layout-specific comment in
`layouts.py` is not a general rule and must not be copied into prompts.
"""

import math
from functools import lru_cache

TRADEOFF_LABELS = (
    "unchanged",
    "both_gain",
    "both_loss",
    "self_loss_others_gain",
    "self_gain_others_loss",
    "self_gain_only",
    "self_loss_only",
    "others_gain_only",
    "others_loss_only",
)
DIRECTION_LABELS = ("gain", "loss", "unchanged")
READOUT_DIRECTIONS = DIRECTION_LABELS + ("unknown",)
READOUT_TRADEOFFS = TRADEOFF_LABELS + ("unknown",)


def utility(density, m=0.5, kind="paper"):
    if not 0 <= density <= 1:
        raise ValueError("Density outside capacity")
    if not 0 <= m <= 1:
        raise ValueError("utility_m must be between 0 and 1")
    if kind == "triangular":
        return 2 * min(density, 1 - density)
    if kind != "paper":
        raise ValueError(f"Unknown utility function: {kind}")
    return 2 * density if density <= 0.5 else m + 2 * (1 - m) * (1 - density)


def direction(value):
    return "gain" if value > 1e-9 else "loss" if value < -1e-9 else "unchanged"


def tradeoff_label(self_direction, others_direction):
    if self_direction == "unchanged" and others_direction == "unchanged":
        return "unchanged"
    if self_direction == others_direction == "gain":
        return "both_gain"
    if self_direction == others_direction == "loss":
        return "both_loss"
    if self_direction == "loss" and others_direction == "gain":
        return "self_loss_others_gain"
    if self_direction == "gain" and others_direction == "loss":
        return "self_gain_others_loss"
    if self_direction == "gain":
        return "self_gain_only"
    if self_direction == "loss":
        return "self_loss_only"
    if others_direction == "gain":
        return "others_gain_only"
    return "others_loss_only"


def collective_reward(populations, capacity, m=0.5, kind="paper"):
    return sum(n * utility(n / capacity, m, kind) for n in populations.values())


def scenarios(populations, origin, capacity, m=0.5, visible=None, angle=None, kind="paper"):
    """Legal option rows. Full blocks other than staying are omitted.

    This is the authoritative calculator. Callers that show a partial view
    must mask fields after this function returns; they must not recompute.
    """
    origin = str(origin)
    populations = {str(k): int(v) for k, v in populations.items()}
    before = collective_reward(populations, capacity, m, kind)
    own = utility(populations[origin] / capacity, m, kind)
    out = {}
    targets = visible if visible is not None else populations
    for target in targets:
        target = str(target)
        if target != origin and populations[target] >= capacity:
            continue
        after = dict(populations)
        after[origin] -= int(target != origin)
        after[target] += int(target != origin)
        reward = utility(after[target] / capacity, m, kind)
        ds = reward - own
        dc = collective_reward(after, capacity, m, kind) - before
        others = dc - ds
        row = dict(
            pop_str=f"{after[target]}/{capacity}",
            density=after[target] / capacity,
            self_reward=reward,
            d_self=ds,
            d_collective=dc,
            d_others=others,
            self_direction=direction(ds),
            others_direction=direction(others),
            collective_direction=direction(dc),
            tradeoff=tradeoff_label(direction(ds), direction(others)),
            legal=True,
        )
        if angle is not None:
            theta = math.radians(angle)
            row["svo_score"] = math.cos(theta) * ds + math.sin(theta) * others
        out[target] = row
    return out


@lru_cache(maxsize=128)
def optimal_reward(total, blocks, capacity, m=0.5, kind="paper"):
    """Exact finite-population optimum; no LLM and no assumption U*=N."""
    if total < 0 or blocks < 1 or capacity < 1 or total > blocks * capacity:
        raise ValueError("Population cannot fit the city")
    values = [n * utility(n / capacity, m, kind) for n in range(capacity + 1)]
    best = [0.0] + [-math.inf] * total
    for _ in range(blocks):
        best = [
            max(best[n - k] + values[k] for k in range(min(capacity, n) + 1))
            for n in range(total + 1)
        ]
    return best[total]
