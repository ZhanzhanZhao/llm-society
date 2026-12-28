"""Concordia-style component bases.

Observation and Plan are context components: each makes one LLM call and
contributes structured context. Decision is the acting component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.opd.agents.conversation import Conversation
from src.opd.data_models import LLMCallRecord
from src.opd.llm.base import LLMClient, LLMResponse, UnrecoverableLLMError
from src.opd.prompts.renderer import load_schema


class EpisodeAborted(RuntimeError):
    def __init__(self, reason: str, stage: str, detail: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.stage = stage
        self.detail = detail


class Component(ABC):
    def __init__(self, name: str):
        self._name = name
        self._last_log: dict[str, Any] = {}

    def name(self) -> str:
        return self._name

    def get_last_log(self) -> dict[str, Any]:
        return dict(self._last_log)


class ContextComponent(Component):
    @abstractmethod
    def pre_act(self, conversation: Conversation, **kwargs: Any) -> Any:
        raise NotImplementedError


class ActingComponent(Component):
    @abstractmethod
    def act(self, conversation: Conversation, **kwargs: Any) -> Any:
        raise NotImplementedError


def record_from_response(
    stage: str,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    response: LLMResponse,
    parsed: dict[str, Any] | None,
    warnings: list[str] | None = None,
    error: str | None = None,
    error_class: str | None = None,
) -> LLMCallRecord:
    return LLMCallRecord(
        stage=stage,
        model=model,
        request_id=response.request_id,
        messages=messages,
        json_schema=schema,
        raw_response=response.text,
        parsed_response=parsed,
        validation_warnings=list(warnings or []),
        latency_ms=response.latency_ms,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        transport_retries=response.transport_retries,
        error=error,
        error_class=error_class,
    )


def call_llm(
    client: LLMClient,
    conversation: Conversation,
    user_text: str,
    stage: str,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
) -> tuple[LLMResponse, list[dict[str, str]], dict[str, Any]]:
    schema = load_schema(stage if stage != "observe" else "observation")
    conversation.append("user", user_text)
    messages = conversation.snapshot()
    try:
        response = client.complete(
            messages=messages,
            json_schema=schema,
            stage=stage,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
    except UnrecoverableLLMError as exc:
        raise EpisodeAborted("unrecoverable_provider_error", stage, str(exc)) from exc
    conversation.append("assistant", response.text)
    return response, messages, schema
