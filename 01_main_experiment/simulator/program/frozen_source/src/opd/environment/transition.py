"""Deterministic environment transition. No LLM involvement."""

from __future__ import annotations

from src.opd.data_models import ActionResolution, DecisionResult
from src.opd.environment.state import Environment


def apply_executed_block(env: Environment, agent_id: int, executed_block: int) -> None:
    current = env.current_block(agent_id)
    if executed_block == current:
        return
    env.locations[agent_id] = executed_block
    env._populations[current] -= 1
    env._populations[executed_block] += 1


def resolve_action(
    env: Environment,
    agent_id: int,
    decision: DecisionResult,
) -> ActionResolution:
    """Resolve a parsed Decision against the live integer state (design §9)."""
    current = env.current_block(agent_id)
    if not decision.valid or decision.move_to_block is None:
        return ActionResolution(
            requested_block=decision.move_to_block,
            executed_block=current,
            status="invalid_model_output",
            moved=False,
            reason="invalid_model_output",
        )

    requested = decision.move_to_block
    if requested == current:
        return ActionResolution(
            requested_block=requested,
            executed_block=current,
            status="stay",
            moved=False,
            reason="requested_current_block",
        )

    if env.populations[requested] >= env.capacity_per_block:
        return ActionResolution(
            requested_block=requested,
            executed_block=current,
            status="invalid_full_destination",
            moved=False,
            reason="destination_capacity_reached",
        )

    return ActionResolution(
        requested_block=requested,
        executed_block=requested,
        status="moved",
        moved=True,
        reason="legal_move",
    )
