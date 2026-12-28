"""Concordia language-model adapter for the local OpenAI-compatible server.

The official GptLanguageModel accepts `api_base` and is the reference for a
custom endpoint. This adapter does not use that class: its GPT-5 parameters
(`reasoning_effort`, `verbosity`, `max_completion_tokens` only) are not the
local server's protocol. Requests always carry an explicit local base URL.
"""

import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from concordia.language_model import language_model

from llm.endpoint import assert_local_endpoint, scrub
from llm.errors import ModelCallError


class LocalOpenAILanguageModel(language_model.LanguageModel):
    def __init__(
        self,
        *,
        model_name,
        base_url,
        api_key,
        capabilities,
        temperature=0.7,
        top_p=0.9,
        max_tokens=800,
        client=None,
        seed=None,
        parse_attempts=2,
    ):
        import openai

        self._model_name = model_name
        self._base_url = assert_local_endpoint(base_url)
        self._capabilities = dict(capabilities or {})
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self._seed = seed
        self._configured_seed = seed
        self.parse_attempts = parse_attempts
        self._client = client or openai.OpenAI(
            api_key=api_key, base_url=self._base_url, max_retries=0
        )
        self.calls = []
        self.json_object = False

    def configuration(self):
        return dict(
            model=self._model_name,
            base_url=self._base_url,
            temperature=self._temperature,
            top_p=self._top_p,
            max_tokens=self._max_tokens,
            seed=self._configured_seed,
            seed_supported=bool(self._capabilities.get("seed", False)),
            capabilities=self._capabilities,
            parse_attempts=self.parse_attempts,
        )

    def _body(self, prompt, *, max_tokens, temperature, top_p, timeout, seed, json_object):
        body = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature if temperature is None else temperature,
            "timeout": timeout,
        }
        if self._capabilities.get("max_tokens", True):
            body["max_tokens"] = max_tokens
        elif self._capabilities.get("max_completion_tokens"):
            body["max_completion_tokens"] = max_tokens
        if top_p is not None and self._capabilities.get("top_p", True):
            body["top_p"] = top_p
        if seed is not None and self._capabilities.get("seed", False):
            body["seed"] = seed
        if json_object and self.json_object and self._capabilities.get("json_object", False):
            body["response_format"] = {"type": "json_object"}
        return body

    def _record_message(self, message):
        raw = (
            message.model_dump()
            if hasattr(message, "model_dump")
            else {"content": getattr(message, "content", None)}
        )
        reasoning = raw.get("reasoning_content", None)
        if reasoning is None:
            reasoning = raw.get("reasoning", None)
        return raw, ("missing" if reasoning is None else "present"), reasoning

    def sample_text(
        self,
        prompt,
        *,
        max_tokens=None,
        terminators: Collection[str] = language_model.DEFAULT_TERMINATORS,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int = language_model.DEFAULT_TOP_K,
        timeout: float = 60,
        seed: int | None = None,
    ) -> str:
        del top_k  # The probed server is not sent top_k; support was not established.
        body = self._body(
            prompt,
            max_tokens=max_tokens or self._max_tokens,
            temperature=temperature,
            top_p=top_p if top_p is not None else self._top_p,
            timeout=timeout,
            seed=self._seed if seed is None else seed,
            json_object=True,
        )
        started = time.monotonic()
        try:
            response = self._client.chat.completions.create(**body)
        except Exception as exc:  # noqa: BLE001
            payload = {
                "ok": False,
                "kind": "network",
                "seconds": round(time.monotonic() - started, 3),
                "params": scrub({k: v for k, v in body.items() if k != "messages"}),
                "prompt": prompt,
                "error": scrub(f"{type(exc).__name__}: {exc}"),
                "reasoning_status": "missing",
                "output_chars": 0,
            }
            self.calls.append(payload)
            raise ModelCallError("network", payload["error"], payload) from exc
        choice = response.choices[0]
        raw, status, reasoning = self._record_message(choice.message)
        content = choice.message.content or ""
        for terminator in terminators:
            if terminator and terminator in content:
                content = content.split(terminator, 1)[0]
        usage = getattr(response, "usage", None)
        usage_payload = None
        if usage is not None:
            usage_payload = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }
        payload = {
            "ok": True,
            "seconds": round(time.monotonic() - started, 3),
            "usage": usage_payload,
            "params": {k: v for k, v in body.items() if k != "messages"},
            "prompt": prompt,
            "content": content,
            "parsed": None,
            "output_chars": len(content),
            "finish_reason": choice.finish_reason,
            "response_model": getattr(response, "model", None),
            "message": raw,
            "reasoning_status": status,
            "reasoning": reasoning,
        }
        if hasattr(usage, "model_dump"):
            payload["usage"] = usage.model_dump()
        self.calls.append(payload)
        return content

    def sample_choice(
        self,
        prompt,
        responses: Sequence[str],
        *,
        seed: int | None = None,
    ) -> tuple[int, str, Mapping[str, Any]]:
        menu = "\n".join(responses)
        asked = (
            prompt + "\nReply with exactly one of the following strings and no other text:\n" + menu
        )
        previous = self.json_object
        self.json_object = False
        last = ""
        try:
            for attempt in range(1, self.parse_attempts + 1):
                last = self.sample_text(
                    asked, max_tokens=min(self._max_tokens, 64), terminators=(), seed=seed
                ).strip()
                valid = last in responses and self.calls[-1].get("finish_reason") != "length"
                self.calls[-1]["parsed"] = valid
                self.calls[-1]["attempt"] = attempt
                if valid:
                    return responses.index(last), last, {"attempts": attempt, "raw": last}
        finally:
            self.json_object = previous
        raise language_model.InvalidResponseError(
            f"Choice was not one of the options. Last text: {last}"
        )
