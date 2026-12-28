"""Plan context component: verbalized reasoning only, no Memory in baseline."""

from __future__ import annotations

from src.opd.agents.components import ContextComponent, EpisodeAborted, call_llm, record_from_response
from src.opd.agents.conversation import Conversation
from src.opd.agents.validator import SchemaValidationError, validate_plan
from src.opd.config.models import ExperimentConfig
from src.opd.data_models import CanonicalObservation, PlanResult
from src.opd.llm.base import LLMClient
from src.opd.prompts.renderer import render_plan_request


class PlanComponent(ContextComponent):
    def __init__(self, client: LLMClient, config: ExperimentConfig):
        super().__init__("plan")
        self.client = client
        self.config = config

    def pre_act(
        self,
        conversation: Conversation,
        observation: CanonicalObservation,
        **kwargs,
    ) -> PlanResult:
        request = render_plan_request(observation)
        response, messages, schema = call_llm(
            self.client,
            conversation,
            request,
            stage="plan",
            max_output_tokens=self.config.model.max_output_tokens.plan,
            temperature=self.config.model.temperature,
            top_p=self.config.model.top_p,
            seed=self.config.model.model_seed,
        )
        try:
            plan = validate_plan(response.text)
        except SchemaValidationError as exc:
            record = record_from_response(
                "plan",
                self.client.model_name,
                messages,
                schema,
                response,
                None,
                error=str(exc),
                error_class="schema_validation_error",
            )
            self._last_log = {"call": record.to_dict()}
            raise EpisodeAborted("plan_schema_failure", "plan", str(exc)) from exc

        record = record_from_response(
            "plan",
            self.client.model_name,
            messages,
            schema,
            response,
            plan.to_dict(),
        )
        self._last_log = {"call": record.to_dict(), "plan": plan.to_dict()}
        return plan
