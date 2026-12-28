from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError


class DecisionOutput(BaseModel):
    thinking: str = Field(..., description="Short explanation of the decision")
    move_to_block: str = Field(..., description="Chosen block id")


def normalize_model_text(text: str) -> str:
    return (
        (text or "")
        .replace("\u00a0", " ")
        .replace("\u200b", "")
        .replace("\u200e", "")
        .replace("\u200f", "")
        .replace("\uff0c", ",")
        .replace("\uff1a", ":")
        .replace("\uff1b", ";")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


def extract_json_candidates(text: str) -> List[str]:
    import re

    candidates: List[str] = []
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not json_match:
        json_match = re.search(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
    if json_match:
        candidates.append(json_match.group(1))
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            break
        end = text.rfind("}")
        if end != -1 and end > start:
            candidates.append(text[start : end + 1])
        idx = start + 1
    return candidates


def parse_final_decision(text: str) -> DecisionOutput | None:
    normalized = normalize_model_text(text)
    for candidate in extract_json_candidates(normalized):
        try:
            data = json.loads(candidate)
            return DecisionOutput.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            continue

    # Regex fallback for malformed JSON like:
    # "move_to_block":"4\n"
    # Keep this narrow and conservative: only recover the move value.
    move_match = re.search(
        r'"move_to_block"\s*:\s*"?(?P<value>[A-Za-z0-9_-]+)"?',
        normalized,
    )
    if move_match:
        return DecisionOutput(
            thinking="Recovered move_to_block via regex fallback from malformed JSON.",
            move_to_block=move_match.group("value"),
        )
    return None


def run_langchain_decision_turn(
    *,
    model: Any,
    messages: List[BaseMessage],
    tools: List[Any],
    max_tool_calls: int,
    max_parse_attempts: int,
    fallback_move_to_block: str,
) -> tuple[Dict[str, str], str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    tool_map = {tool.name: tool for tool in tools}
    prompt_messages: List[BaseMessage] = list(messages)
    trace: List[Dict[str, Any]] = []
    raw_outputs: List[Dict[str, Any]] = []

    for attempt in range(max_parse_attempts):
        ai_message: AIMessage = model.invoke(prompt_messages)
        raw_text = ai_message.content if isinstance(ai_message.content, str) else str(ai_message.content)
        raw_outputs.append(
            {
                "stage": "model_output",
                "attempt": attempt + 1,
                "content": raw_text,
                "tool_calls": ai_message.tool_calls,
            }
        )

        if ai_message.tool_calls:
            if len(trace) >= max_tool_calls:
                prompt_messages.append(HumanMessage(content="Tool budget exhausted. Return final JSON now."))
                continue

            for tool_call in ai_message.tool_calls:
                tool_name = tool_call["name"]
                tool = tool_map.get(tool_name)
                if tool is None:
                    tool_result: Dict[str, Any] = {"ok": False, "error": f"unknown_tool: {tool_name}"}
                else:
                    try:
                        tool_payload = tool.invoke(tool_call["args"])
                        tool_result = {"ok": True, "tool_name": tool_name, "result": tool_payload}
                    except Exception as exc:
                        tool_result = {"ok": False, "tool_name": tool_name, "error": str(exc)}

                trace.append(
                    {
                        "call_index": len(trace) + 1,
                        "tool_name": tool_name,
                        "args": tool_call.get("args", {}),
                        "result": tool_result,
                    }
                )
                prompt_messages.append(ai_message)
                prompt_messages.append(
                    ToolMessage(
                        content=json.dumps(tool_result, ensure_ascii=False),
                        tool_call_id=tool_call["id"],
                    )
                )
            continue

        parsed = parse_final_decision(raw_text)
        if parsed is not None:
            return parsed.model_dump(), raw_text, trace, raw_outputs

        prompt_messages.append(ai_message)
        prompt_messages.append(
            HumanMessage(
                content='Return valid JSON only with keys "thinking" and "move_to_block".'
            )
        )

    fallback = {
        "thinking": "LangChain decision runner did not converge; fallback to stay.",
        "move_to_block": str(fallback_move_to_block),
    }
    return fallback, raw_outputs[-1]["content"] if raw_outputs else "", trace, raw_outputs
