"""Round-based sequential activation order."""

from __future__ import annotations

import random
from typing import Sequence


def activation_order(
    agent_ids: Sequence[int],
    round_index: int,
    rng: random.Random,
    policy: str,
) -> list[int]:
    order = list(agent_ids)
    if policy == "fixed":
        return order
    if policy == "shuffle_each_round":
        rng.shuffle(order)
        return order
    raise ValueError(f"unknown scheduler policy: {policy}")
