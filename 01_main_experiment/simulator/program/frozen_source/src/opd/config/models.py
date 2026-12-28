"""Experiment configuration matching design §12."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: int = 3
    cols: int = 3
    block_count: int = 9
    capacity_per_block: int = 50
    resident_count: int = 225
    initial_assignment: dict = Field(default_factory=lambda: {"method": "seeded_random", "seed": 31001})

    @model_validator(mode="after")
    def _check_grid(self) -> "CityConfig":
        if self.rows * self.cols != self.block_count:
            raise ValueError("rows * cols must equal block_count")
        if self.block_count != 9:
            raise ValueError("Baseline v1.0 requires a 3×3 city")
        return self


class RewardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    function_version: str = "piecewise_v1"
    metric_semantics: str = "after_move_counterfactual_v2"


class ConditionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visibility: Literal["global"] = "global"
    message_board: bool = False
    reflection: bool = False
    explicit_memory: bool = False
    persistent_conversation_across_activations: bool = False


class ArchitectureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stages: list[str] = Field(default_factory=lambda: ["observe", "plan", "decision"])
    observation_llm_call: bool = True
    update_mode: Literal["sequential_deterministic"] = "sequential_deterministic"


class ObservationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expose_collective_reward_history: bool = True
    collective_reward_history_unit: str = "resident_decision_step"
    collective_reward_history_window_steps: int = 225
    collective_reward_history_order: str = "oldest_to_newest"
    pad_incomplete_history: bool = False
    display_decimals: int = 4


class SchedulerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["fixed", "shuffle_each_round"] = "shuffle_each_round"
    seed: int = 31002


class TerminationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_rounds: int = 30
    no_move_early_stop_rounds: Optional[int] = None


class MaxOutputTokens(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observe: int = 700
    plan: int = 500
    decision: int = 50


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str = "fake"
    model: str = "fake-scripted"
    temperature: float = 0
    top_p: float = 1
    max_output_tokens: MaxOutputTokens = Field(default_factory=MaxOutputTokens)
    structured_output: str = "strict_json_schema"
    model_seed: int = 31003
    platform: Optional[str] = None


class FailurePolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_schema_failure: Literal["abort_episode"] = "abort_episode"
    observation_semantic_mismatch: Literal["accept_exact_facts_with_warning"] = "accept_exact_facts_with_warning"
    plan_schema_failure: Literal["abort_episode"] = "abort_episode"
    invalid_decision: Literal["stay"] = "stay"
    full_destination: Literal["stay"] = "stay"
    unrecoverable_provider_error: Literal["abort_episode"] = "abort_episode"
    content_generation_retries: int = 0
    transport_retries: int = 5


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["jsonl"] = "jsonl"
    save_prompts: bool = True
    save_raw_responses: bool = True
    save_state_snapshots: bool = True


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0"
    experiment_id: str = "global_no_board_opd_v1"
    episode_id: str = "ep_0001"
    city: CityConfig = Field(default_factory=CityConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    condition: ConditionConfig = Field(default_factory=ConditionConfig)
    architecture: ArchitectureConfig = Field(default_factory=ArchitectureConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    termination: TerminationConfig = Field(default_factory=TerminationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    failure_policy: FailurePolicyConfig = Field(default_factory=FailurePolicyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def _baseline_invariants(self) -> "ExperimentConfig":
        if self.condition.visibility != "global":
            raise ValueError("Baseline v1.0 only supports visibility=global")
        if self.condition.message_board or self.condition.reflection or self.condition.explicit_memory:
            raise ValueError("Baseline v1.0 disables message_board, reflection, and explicit_memory")
        if self.condition.persistent_conversation_across_activations:
            raise ValueError("Baseline v1.0 discards conversation after each activation")
        if self.architecture.stages != ["observe", "plan", "decision"]:
            raise ValueError("Baseline stages must be [observe, plan, decision]")
        if self.observation.pad_incomplete_history:
            raise ValueError("Baseline must not pad incomplete collective-reward history")
        if self.failure_policy.content_generation_retries != 0:
            raise ValueError("Baseline forbids content-generation retries")
        if self.city.initial_assignment.get("method") not in {"seeded_random", "from_locations"}:
            raise ValueError("initial_assignment.method must be seeded_random or from_locations")
        return self
