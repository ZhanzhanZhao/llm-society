from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool

from local_qwen_alpha_llm import LocalGenerateConfig, LocalQwenAlphaLLM


class LangChainLocalQwenChatModel(BaseChatModel):
    model_path: str
    lr_pt: str
    alpha: float = 1.0
    nz_threshold: float = 0.0
    device: str = "auto"
    dtype: str | None = None
    generate_cfg: LocalGenerateConfig | None = None

    def __init__(self, shared_llm: LocalQwenAlphaLLM | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self._llm = shared_llm or LocalQwenAlphaLLM(
            model_path=self.model_path,
            lr_pt=self.lr_pt,
            alpha=float(self.alpha),
            nz_threshold=float(self.nz_threshold),
            device=self.device,
            dtype=self.dtype,
            generate_cfg=self.generate_cfg,
        )

    @property
    def _llm_type(self) -> str:
        return "local_qwen_alpha_langchain"

    def close(self) -> None:
        self._llm.close()

    def _normalize_model_text(self, text: str) -> str:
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

    def _extract_json_candidates(self, text: str) -> List[str]:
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

    def _parse_tool_call(self, text: str) -> list[dict[str, Any]]:
        normalized = self._normalize_model_text(text)
        for cand in self._extract_json_candidates(normalized):
            try:
                data = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            tool_name = data.get("tool_name")
            if not isinstance(tool_name, str) or not tool_name:
                continue
            if tool_name == "pythonREPL":
                code = data.get("code", "")
                if isinstance(code, str) and code.strip():
                    return [{"name": tool_name, "args": {"code": code}, "id": "tool-call-1", "type": "tool_call"}]
            else:
                args = data.get("args", {})
                if isinstance(args, dict):
                    return [{"name": tool_name, "args": args, "id": "tool-call-1", "type": "tool_call"}]
        return []

    def _to_qwen_messages(self, messages: list[BaseMessage]) -> list[dict[str, str]]:
        converted: list[dict[str, str]] = []
        for message in messages:
            if isinstance(message, SystemMessage):
                role = "system"
            elif isinstance(message, HumanMessage):
                role = "user"
            else:
                role = "assistant"
            converted.append({"role": role, "content": str(message.content)})
        return converted

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        prompt_messages = self._to_qwen_messages(messages)
        raw_text = self._llm.generate(prompt_messages)
        tool_calls = self._parse_tool_call(raw_text)
        ai_message = AIMessage(content=raw_text, tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=ai_message)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ):
        del tool_choice, kwargs
        tool_map: dict[str, BaseTool] = {}
        for tool in tools:
            if isinstance(tool, BaseTool):
                tool_map[tool.name] = tool
            else:
                raise TypeError("LangChainLocalQwenChatModel.bind_tools expects BaseTool instances")

        def _invoke_with_tools(input_messages: Any) -> AIMessage:
            if not isinstance(input_messages, list):
                raise TypeError("Expected list[BaseMessage] as input to bound tool model")
            return self.invoke(input_messages)

        return RunnableLambda(_invoke_with_tools)
