"""Language-agnostic baseline data models (design §5)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def _as_jsonable(value: Any) -> Any:
    if dataclasses_is_dataclass_instance(value):
        return {k: _as_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_jsonable(v) for v in value]
    return value


def dataclasses_is_dataclass_instance(value: Any) -> bool:
    return hasattr(value, "__dataclass_fields__") and not isinstance(value, type)


@dataclass(frozen=True)
class BlockOption:
    block_id: int
    after_move_population: Optional[int]
    after_move_density: Optional[float]
    after_move_self: Optional[float]
    after_move_dSelf: Optional[float]
    after_move_dCollective: Optional[float]
    is_legal: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CollectiveRewardHistory:
    unit: str
    window_size: int
    observed_length: int
    order: str
    values: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "window_size": self.window_size,
            "observed_length": self.observed_length,
            "order": self.order,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class RawAvailableInformation:
    agent_id: int
    current_block: int
    direct_block_options: tuple[BlockOption, ...]
    collective_reward_history: CollectiveRewardHistory

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "current_block": self.current_block,
            "direct_block_options": [opt.to_dict() for opt in self.direct_block_options],
            "collective_reward_history": self.collective_reward_history.to_dict(),
        }


@dataclass(frozen=True)
class CanonicalObservation:
    agent_id: int
    current_block: int
    direct_observations: tuple[BlockOption, ...]
    collective_reward_history: CollectiveRewardHistory
    llm_summary: str
    llm_collective_reward_history_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "current_block": self.current_block,
            "direct_observations": [opt.to_dict() for opt in self.direct_observations],
            "collective_reward_history": self.collective_reward_history.to_dict(),
            "llm_summary": self.llm_summary,
            "llm_collective_reward_history_summary": self.llm_collective_reward_history_summary,
        }


@dataclass(frozen=True)
class EnvironmentSnapshot:
    episode_id: str
    round_index: int
    activation_index: int
    capacity_per_block: int
    agent_locations: dict[str, int]
    block_populations: list[int]
    collective_reward: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionResolution:
    requested_block: Optional[int]
    executed_block: int
    status: str
    moved: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMCallRecord:
    stage: str
    model: str
    request_id: str
    messages: list[dict[str, str]]
    json_schema: dict[str, Any]
    raw_response: Optional[str]
    parsed_response: Optional[dict[str, Any]]
    validation_warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    transport_retries: int = 0
    error: Optional[str] = None
    error_class: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanResult:
    plan: str

    def to_dict(self) -> dict[str, Any]:
        return {"plan": self.plan}


@dataclass(frozen=True)
class DecisionResult:
    move_to_block: Optional[int]
    valid: bool
    raw_text: Optional[str]
    parse_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
