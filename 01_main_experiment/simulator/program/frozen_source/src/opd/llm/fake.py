"""Scripted / greedy fake LLM for tests and dry runs."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from src.opd.llm.base import LLMClient, LLMResponse


class FakeLLMClient(LLMClient):
    """Returns either a scripted payload or a greedy legal choice.

    The client records every message list it receives so tests can assert
    conversation isolation across activations.
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        handler: Callable[[str, list[dict[str, str]]], Any] | None = None,
        greedy_block: int | None = None,
    ):
        self.model_name = "fake-scripted"
        self.script = list(script or [])
        self.handler = handler
        self.greedy_block = greedy_block
        self.calls: list[dict[str, Any]] = []
        self._script_index = 0
        self._request_counter = 0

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
        del json_schema, max_output_tokens, temperature, top_p, seed
        self._request_counter += 1
        snapshot = [dict(message) for message in messages]
        self.calls.append({"stage": stage, "messages": snapshot})

        if self.handler is not None:
            payload = self.handler(stage, snapshot)
        elif self._script_index < len(self.script):
            payload = self.script[self._script_index]
            self._script_index += 1
        else:
            payload = self._default_payload(stage, snapshot)

        if isinstance(payload, Exception):
            raise payload
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return LLMResponse(
            text=text,
            request_id=f"fake-req-{self._request_counter:04d}",
            latency_ms=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            transport_retries=0,
        )

    def _default_payload(self, stage: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        if stage == "observe":
            return {
                "summary": "All nine blocks are visible. Exact after-move values are as provided.",
                "collective_reward_history_summary": (
                    "No collective reward history is available yet."
                    if "### Recent Collective Reward" not in messages[0]["content"]
                    else "Collective reward history is provided from oldest to newest."
                ),
                "directly_observed_block_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8],
            }
        if stage == "plan":
            return {"plan": "Choose a legal block using the provided after-move values."}
        if stage == "decision":
            block = self.greedy_block if self.greedy_block is not None else _parse_current_block(messages)
            return {"move_to_block": int(block)}
        raise ValueError(f"unknown stage: {stage}")


def _parse_current_block(messages: list[dict[str, str]]) -> int:
    for message in messages:
        content = message.get("content", "")
        marker = "currently living in Block "
        if marker in content:
            rest = content.split(marker, 1)[1]
            digits = []
            for char in rest:
                if char.isdigit():
                    digits.append(char)
                elif digits:
                    break
            if digits:
                return int("".join(digits))
    return 0
