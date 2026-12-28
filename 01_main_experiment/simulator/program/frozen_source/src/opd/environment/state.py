"""Authoritative city state. Location is the source of truth for populations."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

from src.opd.data_models import EnvironmentSnapshot
from src.opd.environment.rewards import agent_rewards, collective_reward, density

BLOCK_COUNT = 9
INVARIANT_EPSILON = 1e-9


class InvariantError(AssertionError):
    pass


@dataclass
class Environment:
    episode_id: str
    capacity_per_block: int
    locations: list[int]
    round_index: int = 0
    activation_index: int = 0
    block_count: int = BLOCK_COUNT

    def __post_init__(self) -> None:
        if self.block_count != BLOCK_COUNT:
            raise ValueError("Baseline city is a 3×3 grid with exactly 9 blocks")
        if self.capacity_per_block <= 0:
            raise ValueError("capacity_per_block must be positive")
        if any(b < 0 or b >= self.block_count for b in self.locations):
            raise ValueError("agent location out of range")
        self._populations = self.populations_from_locations()
        self.assert_invariants()

    @property
    def resident_count(self) -> int:
        return len(self.locations)

    @property
    def agent_ids(self) -> list[int]:
        return list(range(self.resident_count))

    @property
    def populations(self) -> list[int]:
        return list(self._populations)

    @property
    def collective_reward(self) -> float:
        return collective_reward(self._populations, self.capacity_per_block)

    def density_of(self, block_id: int) -> float:
        return density(self._populations[block_id], self.capacity_per_block)

    def current_block(self, agent_id: int) -> int:
        return self.locations[agent_id]

    def populations_from_locations(self) -> list[int]:
        counts = [0] * self.block_count
        for block in self.locations:
            counts[block] += 1
        return counts

    def snapshot(self) -> EnvironmentSnapshot:
        return EnvironmentSnapshot(
            episode_id=self.episode_id,
            round_index=self.round_index,
            activation_index=self.activation_index,
            capacity_per_block=self.capacity_per_block,
            agent_locations={str(i): loc for i, loc in enumerate(self.locations)},
            block_populations=self.populations,
            collective_reward=self.collective_reward,
        )

    def copy(self) -> "Environment":
        cloned = copy.deepcopy(self)
        return cloned

    def assert_invariants(self) -> None:
        recomputed = self.populations_from_locations()
        if recomputed != self._populations:
            raise InvariantError(
                f"population cache out of sync: cached={self._populations} from_locations={recomputed}"
            )
        if sum(self._populations) != self.resident_count:
            raise InvariantError("sum(x) != N")
        for block_id, count in enumerate(self._populations):
            if count < 0 or count > self.capacity_per_block:
                raise InvariantError(f"block {block_id} population {count} outside [0, H]")
        rewards = agent_rewards(self.locations, self._populations, self.capacity_per_block)
        if abs(sum(rewards) - self.collective_reward) > INVARIANT_EPSILON:
            raise InvariantError("collective reward != sum of agent rewards")

    @classmethod
    def initialize_from_locations(
        cls,
        locations: list[int],
        capacity_per_block: int,
        episode_id: str,
    ) -> "Environment":
        return cls(
            episode_id=episode_id,
            capacity_per_block=capacity_per_block,
            locations=list(locations),
        )

    @classmethod
    def initialize_seeded_random(
        cls,
        resident_count: int,
        capacity_per_block: int,
        seed: int,
        episode_id: str,
        block_count: int = BLOCK_COUNT,
    ) -> "Environment":
        if resident_count > block_count * capacity_per_block:
            raise ValueError("resident_count exceeds total city capacity")
        rng = random.Random(seed)
        populations = [0] * block_count
        locations = [0] * resident_count
        for agent_id in range(resident_count):
            candidates = [b for b in range(block_count) if populations[b] < capacity_per_block]
            if not candidates:
                raise ValueError("no remaining capacity while assigning agents")
            block = rng.choice(candidates)
            locations[agent_id] = block
            populations[block] += 1
        env = cls(
            episode_id=episode_id,
            capacity_per_block=capacity_per_block,
            locations=locations,
            block_count=block_count,
        )
        env.assert_invariants()
        return env
