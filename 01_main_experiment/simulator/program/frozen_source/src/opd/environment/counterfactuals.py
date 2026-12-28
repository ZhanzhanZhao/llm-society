"""After-move counterfactual metrics for all 9 candidate blocks."""

from __future__ import annotations

from src.opd.data_models import BlockOption
from src.opd.environment.rewards import collective_reward, self_reward
from src.opd.environment.state import Environment


def _counterfactual_populations(
    populations: list[int],
    current_block: int,
    target_block: int,
    capacity: int,
) -> list[int] | None:
    if target_block == current_block:
        return list(populations)
    if populations[target_block] >= capacity:
        return None
    updated = list(populations)
    updated[current_block] -= 1
    updated[target_block] += 1
    return updated


def option_for_block(env: Environment, agent_id: int, target_block: int) -> BlockOption:
    current = env.current_block(agent_id)
    capacity = env.capacity_per_block
    populations = env.populations
    after = _counterfactual_populations(populations, current, target_block, capacity)
    if after is None:
        return BlockOption(
            block_id=target_block,
            after_move_population=None,
            after_move_density=None,
            after_move_self=None,
            after_move_dSelf=None,
            after_move_dCollective=None,
            is_legal=False,
        )

    after_population = after[target_block]
    after_density = after_population / capacity
    after_self = self_reward(after_density)
    current_self = self_reward(populations[current] / capacity)
    after_collective = collective_reward(after, capacity)
    before_collective = collective_reward(populations, capacity)
    return BlockOption(
        block_id=target_block,
        after_move_population=after_population,
        after_move_density=after_density,
        after_move_self=after_self,
        after_move_dSelf=after_self - current_self,
        after_move_dCollective=after_collective - before_collective,
        is_legal=True,
    )


def for_all_blocks(env: Environment, agent_id: int) -> tuple[BlockOption, ...]:
    return tuple(option_for_block(env, agent_id, block_id) for block_id in range(env.block_count))
