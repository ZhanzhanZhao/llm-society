"""Concordia EntityAgent analog: Observe and Plan then Decision, one conversation."""

from __future__ import annotations

from dataclasses import dataclass

from src.opd.agents.conversation import Conversation, ConversationFactory
from src.opd.agents.decision import DecisionComponent
from src.opd.agents.observation import ObservationComponent
from src.opd.agents.planning import PlanComponent
from src.opd.data_models import CanonicalObservation, DecisionResult, PlanResult, RawAvailableInformation


@dataclass
class ActivationTrace:
    observation: CanonicalObservation
    plan: PlanResult
    decision: DecisionResult
    llm_calls: list[dict]
    component_logs: dict


class ResidentEntityAgent:
    """One resident policy.

    Concordia maps Observe/Plan onto context components and Decision onto the
    acting component. Unlike independent Concordia context components, Plan
    consumes the program-merged CanonicalObservation from Observe.
    """

    CONTEXT_ORDER = ("observation", "plan")

    def __init__(
        self,
        observation: ObservationComponent,
        plan: PlanComponent,
        decision: DecisionComponent,
        conversation_factory: ConversationFactory,
    ):
        self.observation = observation
        self.plan = plan
        self.decision = decision
        self.conversation_factory = conversation_factory
        self.used_components = ["observation", "plan", "decision"]

    def act(self, available: RawAvailableInformation) -> ActivationTrace:
        conversation = self.conversation_factory.fresh()
        try:
            observation = self.observation.pre_act(conversation, available=available)
            plan = self.plan.pre_act(conversation, observation=observation)
            decision = self.decision.act(conversation)
            llm_calls = [
                self.observation.get_last_log()["call"],
                self.plan.get_last_log()["call"],
                self.decision.get_last_log()["call"],
            ]
            return ActivationTrace(
                observation=observation,
                plan=plan,
                decision=decision,
                llm_calls=llm_calls,
                component_logs={
                    "observation": self.observation.get_last_log(),
                    "plan": self.plan.get_last_log(),
                    "decision": self.decision.get_last_log(),
                },
            )
        finally:
            self.conversation_factory.discard(conversation)
            # Isolation invariant: the object must not retain messages.
            assert conversation.closed
            assert conversation.messages == []
