"""Observation context component: one LLM call, then merge exact simulator facts."""

from __future__ import annotations

from src.opd.agents.components import ContextComponent, EpisodeAborted, call_llm, record_from_response
from src.opd.agents.conversation import Conversation
from src.opd.agents.validator import SchemaValidationError, validate_observation
from src.opd.config.models import ExperimentConfig
from src.opd.data_models import CanonicalObservation, RawAvailableInformation
from src.opd.llm.base import LLMClient
from src.opd.prompts.renderer import render_observe_request


class ObservationComponent(ContextComponent):
    def __init__(self, client: LLMClient, config: ExperimentConfig):
        super().__init__("observation")
        self.client = client
        self.config = config

    def pre_act(
        self,
        conversation: Conversation,
        available: RawAvailableInformation,
        **kwargs,
    ) -> CanonicalObservation:
        request = render_observe_request(
            available,
            display_decimals=self.config.observation.display_decimals,
            history_window_size=self.config.observation.collective_reward_history_window_steps,
        )
        response, messages, schema = call_llm(
            self.client,
            conversation,
            request,
            stage="observe",
            max_output_tokens=self.config.model.max_output_tokens.observe,
            temperature=self.config.model.temperature,
            top_p=self.config.model.top_p,
            seed=self.config.model.model_seed,
        )
        try:
            parsed, warnings = validate_observation(response.text)
        except SchemaValidationError as exc:
            record = record_from_response(
                "observe",
                self.client.model_name,
                messages,
                schema,
                response,
                None,
                error=str(exc),
                error_class="schema_validation_error",
            )
            self._last_log = {"call": record.to_dict()}
            raise EpisodeAborted("observation_schema_failure", "observe", str(exc)) from exc

        observation = CanonicalObservation(
            agent_id=available.agent_id,
            current_block=available.current_block,
            direct_observations=available.direct_block_options,
            collective_reward_history=available.collective_reward_history,
            llm_summary=parsed.summary,
            llm_collective_reward_history_summary=parsed.collective_reward_history_summary,
        )
        record = record_from_response(
            "observe",
            self.client.model_name,
            messages,
            schema,
            response,
            parsed.model_dump(),
            warnings=warnings,
        )
        self._last_log = {
            "call": record.to_dict(),
            "canonical_observation": observation.to_dict(),
            "observation_validation": {"validation_warnings": warnings},
        }
        return observation
