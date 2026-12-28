"""Concordia Game Master analog: legality + deterministic update, never an LLM."""

from __future__ import annotations

from src.opd.data_models import ActionResolution, DecisionResult
from src.opd.environment.state import Environment
from src.opd.environment.transition import apply_executed_block, resolve_action


class SchellingGameMaster:
    """Environment authority. Baseline does not use an LLM Game Master."""

    def __init__(self, env: Environment):
        self.env = env

    def resolve_and_update(self, agent_id: int, decision: DecisionResult) -> ActionResolution:
        resolution = resolve_action(self.env, agent_id, decision)
        apply_executed_block(self.env, agent_id, resolution.executed_block)
        self.env.assert_invariants()
        return resolution
