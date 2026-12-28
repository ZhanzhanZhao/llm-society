from __future__ import annotations

from typing import Any, Dict, Mapping


def compute_self_utility(density: float, utility_m: float = 0.5) -> float:
    d = float(density)
    m = float(utility_m)
    if 0.0 <= d <= 0.5:
        return 2.0 * d
    return m + 2.0 * (1.0 - m) * (1.0 - d)


def compute_collective_utility(
    populations: Mapping[str, int],
    block_capacity: int,
    utility_m: float = 0.5,
) -> float:
    cap = int(block_capacity)
    if cap <= 0:
        raise ValueError("block_capacity must be > 0")
    total = 0.0
    for _, pop in populations.items():
        p = int(pop)
        density = p / cap
        total += p * compute_self_utility(density, utility_m=utility_m)
    return total


def evaluate_move_option(
    current_block: str,
    target_block: str,
    populations: Mapping[str, int],
    block_capacity: int,
    utility_m: float = 0.5,
) -> Dict[str, Any]:
    cap = int(block_capacity)
    if cap <= 0:
        raise ValueError("block_capacity must be > 0")
    if current_block not in populations:
        raise ValueError("current_block not found in populations")
    if target_block not in populations:
        raise ValueError("target_block not found in populations")

    current_pop = int(populations[current_block])
    target_pop = int(populations[target_block])
    is_move = target_block != current_block
    is_target_full = target_pop >= cap
    is_valid_move = (not is_move) or (target_pop < cap)

    self_before = compute_self_utility(current_pop / cap, utility_m=utility_m)
    collective_before = compute_collective_utility(populations, cap, utility_m=utility_m)

    if is_move and is_valid_move:
        updated = {k: int(v) for k, v in populations.items()}
        updated[current_block] -= 1
        updated[target_block] += 1
        self_after = compute_self_utility(updated[target_block] / cap, utility_m=utility_m)
        collective_after = compute_collective_utility(updated, cap, utility_m=utility_m)
    else:
        self_after = self_before
        collective_after = collective_before

    return {
        "current_block": str(current_block),
        "target_block": str(target_block),
        "is_valid_move": bool(is_valid_move),
        "is_target_full": bool(is_target_full),
        "self_before": self_before,
        "self_after": self_after,
        "d_self": self_after - self_before,
        "collective_before": collective_before,
        "collective_after": collective_after,
        "d_collective": collective_after - collective_before,
    }
