"""Self-reward and collective reward. Simulator is the only source of truth."""

from __future__ import annotations

from typing import Sequence

REWARD_FUNCTION_VERSION = "piecewise_v1"
METRIC_SEMANTICS = "after_move_counterfactual_v2"


def self_reward(density: float) -> float:
    """u(ρ): peak 1.0 at ρ=0.5; u(0)=0; u(1)=0.5."""
    if density <= 0.5:
        return 2.0 * density
    return 1.5 - density


def collective_reward(populations: Sequence[int], capacity: int) -> float:
    """R(x) = Σ_b x[b] × u(x[b] / H)."""
    if capacity <= 0:
        raise ValueError("capacity must be a positive integer")
    total = 0.0
    for count in populations:
        total += count * self_reward(count / capacity)
    return total


def density(population: int, capacity: int) -> float:
    return population / capacity


def block_reward(population: int, capacity: int) -> float:
    return population * self_reward(density(population, capacity))


def agent_rewards(locations: Sequence[int], populations: Sequence[int], capacity: int) -> list[float]:
    dens = [density(p, capacity) for p in populations]
    return [self_reward(dens[block]) for block in locations]
