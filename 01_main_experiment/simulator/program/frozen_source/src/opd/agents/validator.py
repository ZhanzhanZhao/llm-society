"""JSON schema / semantic validators for Observe, Plan, and Decision."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.opd.data_models import DecisionResult, PlanResult


class ObservationLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1, max_length=2000)
    collective_reward_history_summary: str = Field(min_length=1, max_length=1000)
    directly_observed_block_ids: list[int]

    @field_validator("directly_observed_block_ids")
    @classmethod
    def _ids(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)):
            raise ValueError("directly_observed_block_ids must be unique")
        for item in value:
            if not isinstance(item, int) or isinstance(item, bool) or item < 0 or item > 8:
                raise ValueError("block ids must be integers in 0..8")
        return value


class PlanLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan: str = Field(min_length=1, max_length=2000)


class DecisionLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    move_to_block: int

    @field_validator("move_to_block")
    @classmethod
    def _block(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 8:
            raise ValueError("move_to_block must be an integer in 0..8")
        return value


class SchemaValidationError(ValueError):
    pass


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise SchemaValidationError("empty response")
    candidates = [text]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])
    seen: set[str] = set()
    last_error: Exception | None = None
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(payload, dict):
            last_error = SchemaValidationError("JSON root is not an object")
            continue
        return payload
    raise SchemaValidationError(f"could not parse JSON object: {last_error}")


def _pydantic_error(exc: ValidationError) -> SchemaValidationError:
    return SchemaValidationError(exc.errors())


def validate_observation(raw: str) -> tuple[ObservationLLMOutput, list[str]]:
    payload = parse_json_object(raw)
    try:
        parsed = ObservationLLMOutput.model_validate(payload)
    except ValidationError as exc:
        raise _pydantic_error(exc) from exc
    expected = set(range(9))
    warnings: list[str] = []
    if set(parsed.directly_observed_block_ids) != expected:
        warnings.append(
            "directly_observed_block_ids != [0,1,2,3,4,5,6,7,8]; "
            f"got {parsed.directly_observed_block_ids}"
        )
    return parsed, warnings


def validate_plan(raw: str) -> PlanResult:
    payload = parse_json_object(raw)
    try:
        parsed = PlanLLMOutput.model_validate(payload)
    except ValidationError as exc:
        raise _pydantic_error(exc) from exc
    return PlanResult(plan=parsed.plan)


def validate_decision(raw: str) -> DecisionResult:
    try:
        payload = parse_json_object(raw)
        parsed = DecisionLLMOutput.model_validate(payload)
    except (SchemaValidationError, ValidationError) as exc:
        return DecisionResult(
            move_to_block=None,
            valid=False,
            raw_text=raw,
            parse_error=str(exc),
        )
    return DecisionResult(move_to_block=parsed.move_to_block, valid=True, raw_text=raw)
