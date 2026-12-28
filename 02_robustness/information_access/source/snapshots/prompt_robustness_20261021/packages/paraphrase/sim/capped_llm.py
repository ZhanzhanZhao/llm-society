"""OpenAI-compatible client with capped retries and token accounting.

The endpoint is taken from environment variables, so no key is stored in the code:
  QWEN_BASE_URL   default REPLACE_WITH_API_BASE
  QWEN_API_KEY    required
  QWEN_MODEL      default Qwen3-8B (the name the server lists under /v1/models)
  QWEN_PROXY      optional, e.g. socks5://127.0.0.1:1082 when the server is reached through a VPN client
Every call sends one user message, temperature 0, with Qwen3 thinking switched off.
"""
import os
import threading
import time

from openai import OpenAI

PLATFORM = "local"
MAX_API_ATTEMPTS = 8
BASE_URL = os.environ.get("QWEN_BASE_URL", __import__("os").environ.get("LLM_BASE_URL", ""))
API_MODEL = os.environ.get("QWEN_MODEL", "Qwen3-8B")
PROXY = os.environ.get("QWEN_PROXY")
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


class FatalAPIError(RuntimeError):
    """Auth failure; retrying cannot help."""


def account_usage_usd(platform=PLATFORM):
    return float("nan")  # a self-hosted server has no billing endpoint


def estimate_cost_usd(model, prompt_tokens, completion_tokens):
    return 0.0


class LLM:
    def __init__(self, model_name, platform=PLATFORM, api_key=None, key_start_index=0):
        key = api_key or os.environ.get("QWEN_API_KEY")
        if not key:
            raise ValueError("Set QWEN_API_KEY (and, if needed, QWEN_BASE_URL / QWEN_MODEL / QWEN_PROXY) before running.")
        self.model_name = model_name
        self.platform = platform
        self.api_model = API_MODEL
        if PROXY:
            import httpx
            self.client = OpenAI(api_key=key, base_url=BASE_URL, timeout=120,
                                 http_client=httpx.Client(proxy=PROXY, trust_env=False, timeout=120))
        else:
            self.client = OpenAI(api_key=key, base_url=BASE_URL, timeout=120)
        self.extra_body = dict(EXTRA_BODY)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.n_calls = 0
        self._lock = threading.Lock()

    def generate(self, prompt, temperature=0, max_tokens=4096):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        last_err = None
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                c = self.client.chat.completions.create(model=self.api_model, messages=messages, temperature=temperature,
                                                        max_tokens=max_tokens, extra_body=self.extra_body)
                with self._lock:
                    self.n_calls += 1
                    if c.usage:
                        self.prompt_tokens += c.usage.prompt_tokens or 0
                        self.completion_tokens += c.usage.completion_tokens or 0
                text = c.choices[0].message.content if c.choices else None
                if text:
                    return text
                last_err = "empty content"
            except Exception as e:  # network / server errors
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                if "401" in str(e) or "invalid" in str(e).lower() and "key" in str(e).lower():
                    raise FatalAPIError(last_err) from e
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"LLM call failed after {MAX_API_ATTEMPTS} attempts: {last_err}")
