"""OpenAI-compatible client with transport retries only."""

from __future__ import annotations

import time
from typing import Any, Optional

from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from constant import API_KEY_MAP, BASE_URL_MAP, MODEL_EXTRA_BODY_RULES, MODEL_PLATFORM_MAPPING
from src.opd.llm.base import LLMClient, LLMResponse, UnrecoverableLLMError
from src.opd.prompts.renderer import schema_for_api


class OpenAICompatClient(LLMClient):
    def __init__(
        self,
        model: str,
        platform: str | None = None,
        api_key: str | None = None,
        transport_retries: int = 5,
    ):
        self.model_name = model
        self.platform = platform or MODEL_PLATFORM_MAPPING.get(model, "openai")
        self.transport_retries = transport_retries
        self._token_param = "max_completion_tokens"
        mapped = API_KEY_MAP.get(self.platform)
        if api_key:
            keys = [api_key]
        elif isinstance(mapped, list):
            keys = mapped
        elif isinstance(mapped, str) and mapped and not mapped.endswith("_API_KEY"):
            keys = [mapped]
        else:
            import os

            env_key = os.environ.get(f"{self.platform.upper()}_API_KEY")
            keys = [env_key] if env_key else []
        if not keys:
            raise ValueError(f"No API keys found for platform {self.platform}")
        self.api_keys = keys
        self._key_index = 0
        self.client = self._make_client()

    def _make_client(self) -> OpenAI:
        return OpenAI(api_key=self.api_keys[self._key_index], base_url=BASE_URL_MAP.get(self.platform))

    def _rotate_key(self) -> None:
        self._key_index = (self._key_index + 1) % len(self.api_keys)
        self.client = self._make_client()

    def _extra_body(self) -> dict:
        model_lower = self.model_name.lower()
        for rule in MODEL_EXTRA_BODY_RULES:
            platforms = rule.get("platforms")
            if platforms and self.platform not in platforms:
                continue
            needles = rule.get("model_contains", [])
            if needles and not any(part.lower() in model_lower for part in needles):
                continue
            return dict(rule.get("extra_body", {}))
        return {}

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
        del stage
        schema = schema_for_api(json_schema)
        retries = 0
        last_error: Exception | None = None
        response_format_mode = "json_schema"

        while retries <= self.transport_retries:
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "top_p": top_p,
                    self._token_param: max_output_tokens,
                }
                extra = self._extra_body()
                if extra:
                    kwargs["extra_body"] = extra
                if seed is not None:
                    kwargs["seed"] = seed
                if response_format_mode == "json_schema":
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.get("title", "response") if False else "response",
                            "strict": True,
                            "schema": schema,
                        },
                    }
                elif response_format_mode == "json_object":
                    kwargs["response_format"] = {"type": "json_object"}

                started = time.perf_counter()
                completion = self.client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - started) * 1000.0
                text = ""
                if getattr(completion, "choices", None):
                    text = completion.choices[0].message.content or ""
                if not text:
                    raise UnrecoverableLLMError("empty model content", "empty_content")
                usage = getattr(completion, "usage", None)
                request_id = getattr(completion, "id", None) or f"openai-{int(time.time() * 1000)}"
                return LLMResponse(
                    text=text,
                    request_id=str(request_id),
                    latency_ms=latency_ms,
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                    transport_retries=retries,
                    raw=completion,
                )
            except UnrecoverableLLMError:
                raise
            except (APIConnectionError, RateLimitError) as exc:
                last_error = exc
                retries += 1
                self._rotate_key()
                time.sleep(min(2 ** retries, 16))
            except APIError as exc:
                message = str(exc).lower()
                if "json_schema" in message and response_format_mode == "json_schema":
                    response_format_mode = "json_object"
                    continue
                if "json_object" in message and response_format_mode == "json_object":
                    response_format_mode = "none"
                    continue
                if "max_completion_tokens" in message and "not supported" in message:
                    self._token_param = "max_tokens"
                    continue
                if "max_tokens" in message and "not supported" in message:
                    self._token_param = "max_completion_tokens"
                    continue
                last_error = exc
                retries += 1
                self._rotate_key()
                time.sleep(min(2 ** retries, 16))
            except AuthenticationError as exc:
                raise UnrecoverableLLMError(str(exc), "authentication_error") from exc
            except Exception as exc:
                message = str(exc).lower()
                if "'max_completion_tokens' is not supported" in message:
                    self._token_param = "max_tokens"
                    continue
                if "'max_tokens' is not supported" in message:
                    self._token_param = "max_completion_tokens"
                    continue
                last_error = exc
                retries += 1
                time.sleep(min(2 ** retries, 16))

        raise UnrecoverableLLMError(str(last_error) if last_error else "provider error")
