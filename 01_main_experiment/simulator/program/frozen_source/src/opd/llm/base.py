"""LLM client interfaces. Components never write environment state."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMResponse:
    text: str
    request_id: str
    latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    transport_retries: int = 0
    raw: Any = None


class UnrecoverableLLMError(RuntimeError):
    def __init__(self, message: str, error_class: str = "unrecoverable_provider_error"):
        super().__init__(message)
        self.error_class = error_class


class LLMClient(ABC):
    model_name: str = "unknown"

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        stage: str,
        max_output_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        raise NotImplementedError
