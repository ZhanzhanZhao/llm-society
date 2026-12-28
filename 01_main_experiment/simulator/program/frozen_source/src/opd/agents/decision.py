"""Decision acting component: behavior only, no thinking field."""

from __future__ import annotations

from src.opd.agents.components import ActingComponent, call_llm, record_from_response
from src.opd.agents.conversation import Conversation
from src.opd.agents.validator import validate_decision
from src.opd.config.models import ExperimentConfig
from src.opd.data_models import DecisionResult
from src.opd.llm.base import LLMClient
from src.opd.prompts.renderer import render_decision_request


class DecisionComponent(ActingComponent):
    def __init__(self, client: LLMClient, config: ExperimentConfig):
        super().__init__("decision")
        self.client = client
        self.config = config

    def act(self, conversation: Conversation, **kwargs) -> DecisionResult:
        request = render_decision_request()
        response, messages, schema = call_llm(
            self.client,
            conversation,
            request,
            stage="decision",
            max_output_tokens=self.config.model.max_output_tokens.decision,
            temperature=self.config.model.temperature,
            top_p=self.config.model.top_p,
            seed=self.config.model.model_seed,
        )
        decision = validate_decision(response.text)
        record = record_from_response(
            "decision",
            self.client.model_name,
            messages,
            schema,
            response,
            {"move_to_block": decision.move_to_block} if decision.valid else None,
            error=decision.parse_error,
            error_class=None if decision.valid else "invalid_model_output",
        )
        self._last_log = {"call": record.to_dict(), "decision": decision.to_dict()}
        return decision
