"""Visibility policies. Baseline uses global; local variants are not wired into the runner."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.opd.data_models import BlockOption, CollectiveRewardHistory, RawAvailableInformation
from src.opd.environment.state import Environment


class VisibilityPolicy(ABC):
    @abstractmethod
    def visible_blocks(self, env: Environment, agent_id: int) -> list[int]:
        raise NotImplementedError

    def build(
        self,
        agent_id: int,
        options: tuple[BlockOption, ...],
        history: CollectiveRewardHistory,
        current_block: int,
    ) -> RawAvailableInformation:
        visible = set(self.visible_blocks_from_current(current_block))
        filtered = tuple(opt for opt in options if opt.block_id in visible)
        return RawAvailableInformation(
            agent_id=agent_id,
            current_block=current_block,
            direct_block_options=filtered,
            collective_reward_history=history,
        )

    def visible_blocks_from_current(self, current_block: int) -> list[int]:
        raise NotImplementedError


class GlobalVisibilityPolicy(VisibilityPolicy):
    def visible_blocks(self, env: Environment, agent_id: int) -> list[int]:
        return list(range(env.block_count))

    def visible_blocks_from_current(self, current_block: int) -> list[int]:
        del current_block
        return list(range(9))


class OwnOnlyVisibilityPolicy(VisibilityPolicy):
    """Extension interface. Not used by the baseline runner."""

    def visible_blocks(self, env: Environment, agent_id: int) -> list[int]:
        return [env.current_block(agent_id)]

    def visible_blocks_from_current(self, current_block: int) -> list[int]:
        return [current_block]


def von_neumann_neighbors(block_id: int, rows: int = 3, cols: int = 3) -> list[int]:
    r, c = divmod(block_id, cols)
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.append(nr * cols + nc)
    return out


class OwnNeighborsVisibilityPolicy(VisibilityPolicy):
    """Extension interface. Neighbor topology must be explicit; default is von Neumann."""

    def __init__(self, topology: str = "von_neumann"):
        if topology not in {"von_neumann", "moore"}:
            raise ValueError("topology must be von_neumann or moore")
        self.topology = topology

    def visible_blocks(self, env: Environment, agent_id: int) -> list[int]:
        return self.visible_blocks_from_current(env.current_block(agent_id))

    def visible_blocks_from_current(self, current_block: int) -> list[int]:
        visible = {current_block}
        if self.topology == "von_neumann":
            visible.update(von_neumann_neighbors(current_block))
        else:
            r, c = divmod(current_block, 3)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 3 and 0 <= nc < 3:
                        visible.add(nr * 3 + nc)
        return sorted(visible)
