from __future__ import annotations

from dataclasses import asdict, dataclass, field

from src.opd.environment.rewards import self_reward
from src.opd.environment.state import Environment


@dataclass
class RoundMetrics:
    round_index: int
    populations: list[int]
    densities: list[float]
    collective_reward: float
    requested_moves: int
    executed_moves: int
    stays: int
    invalid_full_destination: int
    invalid_model_output: int
    mean_abs_density_deviation_from_half: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EpisodeMetrics:
    requested_move_rate: float
    executed_move_rate: float
    stay_rate: float
    invalid_full_rate: float
    invalid_output_rate: float
    rounds: list[RoundMetrics] = field(default_factory=list)
    observe_calls: int = 0
    plan_calls: int = 0
    decision_calls: int = 0
    aborted: bool = False
    abort_reason: str | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["rounds"] = [item.to_dict() for item in self.rounds]
        return payload


class MetricsCollector:
    def __init__(self) -> None:
        self.requested_moves = 0
        self.executed_moves = 0
        self.stays = 0
        self.invalid_full = 0
        self.invalid_output = 0
        self.activations = 0
        self.observe_calls = 0
        self.plan_calls = 0
        self.decision_calls = 0
        self.rounds: list[RoundMetrics] = []
        self.aborted = False
        self.abort_reason: str | None = None

    def note_llm_call(self, stage: str) -> None:
        if stage == "observe":
            self.observe_calls += 1
        elif stage == "plan":
            self.plan_calls += 1
        elif stage == "decision":
            self.decision_calls += 1

    def note_resolution(self, status: str, moved: bool, requested_block, executed_block) -> None:
        self.activations += 1
        if status == "invalid_model_output":
            self.invalid_output += 1
        if status == "invalid_full_destination":
            self.invalid_full += 1
        if moved:
            self.executed_moves += 1
        else:
            self.stays += 1
        if requested_block is not None and requested_block != executed_block:
            self.requested_moves += 1
        elif status == "moved":
            self.requested_moves += 1
        elif requested_block is not None and requested_block != executed_block:
            self.requested_moves += 1
        # requested move = intended a different block, including illegal full
        if requested_block is not None and executed_block is not None:
            pass
        if requested_block is not None:
            # recount requested_moves cleanly below via explicit flags
            pass

    def note_action(self, requested_block, current_block, status: str, moved: bool) -> None:
        self.activations += 1
        if requested_block is not None and requested_block != current_block:
            self.requested_moves += 1
        if moved:
            self.executed_moves += 1
        else:
            self.stays += 1
        if status == "invalid_full_destination":
            self.invalid_full += 1
        if status == "invalid_model_output":
            self.invalid_output += 1

    def at_round_end(self, env: Environment, round_index: int) -> RoundMetrics:
        populations = env.populations
        dens = [p / env.capacity_per_block for p in populations]
        deviation = sum(abs(d - 0.5) for d in dens) / len(dens)
        # Per-round deltas would need round-scoped counters; store snapshot metrics here.
        metrics = RoundMetrics(
            round_index=round_index,
            populations=populations,
            densities=dens,
            collective_reward=env.collective_reward,
            requested_moves=self.requested_moves,
            executed_moves=self.executed_moves,
            stays=self.stays,
            invalid_full_destination=self.invalid_full,
            invalid_model_output=self.invalid_output,
            mean_abs_density_deviation_from_half=deviation,
        )
        self.rounds.append(metrics)
        return metrics

    def finalize(self) -> EpisodeMetrics:
        n = max(self.activations, 1)
        return EpisodeMetrics(
            requested_move_rate=self.requested_moves / n,
            executed_move_rate=self.executed_moves / n,
            stay_rate=self.stays / n,
            invalid_full_rate=self.invalid_full / n,
            invalid_output_rate=self.invalid_output / n,
            rounds=list(self.rounds),
            observe_calls=self.observe_calls,
            plan_calls=self.plan_calls,
            decision_calls=self.decision_calls,
            aborted=self.aborted,
            abort_reason=self.abort_reason,
        )
