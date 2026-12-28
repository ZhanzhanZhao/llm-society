"""OpenAI-compatible client with capped retries and token accounting.

shubiaobiao: key and base URL come from the author's global resource list (section "shubiaobiao（Yilin").
Other platforms: read from the original project's constant.py. Keys are never copied into this project.
"""
import os
import sys
import threading
import time

from openai import OpenAI

from resource_keys import read_section

_ORIG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Code_main",
                                     "emergence_of_altruism-prompt-test"))
if _ORIG not in sys.path:
    sys.path.append(_ORIG)
from constant import API_KEY_MAP, BASE_URL_MAP  # noqa: E402

PLATFORM = "shubiaobiao"  # configure via env vars
MAX_API_ATTEMPTS = 8

# Same no-thinking settings as the paper runs
PLATFORM_EXTRA_BODY = {
    ("shubiaobiao", "qwen3"): {"enable_thinking": False},
    # shubiaobiao GLM-4.7 ignores thinking.type; this form disables thinking (verified 2026-10-05)
    ("shubiaobiao", "glm-4.7"): {"chat_template_kwargs": {"enable_thinking": False}},
    ("zhipu", "glm-4.7"): {"thinking": {"type": "disabled"}},
    ("mpxapi", "qwen3"): {"enable_thinking": False},
    ("mpxapi", "glm-4.7"): {"thinking": {"type": "disabled"}},
    ("bailian", "glm-4.7"): {"enable_thinking": False},
    ("apilio-claude", "qwen3"): {"enable_thinking": False},
}
API_MODEL = {("mpxapi", "glm-4.7"): "glm-4.7-guan", ("mpxapi", "claude-sonnet-4-6"): "claude-sonnet-4-6-ssvip",
             ("mpxapi", "claude-opus-4-6"): "claude-opus-4-6-ssvip"}
# Thinking models spend output budget on reasoning; everything else keeps the original 4096.
MODEL_MAX_TOKENS = {"gemini-2.5-pro": 8192, "deepseek-reasoner": 8192}
DEFAULT_MAX_TOKENS = 4096

# shubiaobiao public ratios (2026-10-01); USD per 1M tokens = 2 * ratio (input), * completion_ratio (output)
PRICE_RATIOS = {
    "qwen3-8b": (0.25, 10),
    "qwen3-32b": (1.0, 10),
    "glm-4.7": (1.0, 4),
    "deepseek-chat": (1.0, 1.5),
    "o3-mini": (0.55, 4),
    "gpt-5.6-luna": (0.1, 6),
    "claude-sonnet-4-6": (1.5, 5),
}


class FatalAPIError(RuntimeError):
    """Auth or quota failure; retrying cannot help."""


SECTION = {"shubiaobiao": "shubiaobiao（CUHKSZ，Yilin", "apilio-luna": "apilio-luna", "apilio-claude": "apilio-claude",
           "apilio-glm": "apilio-glm", "zhipu": "zhipu-cuhksz3", "bailian": "阿里云百炼专属 workspace", "mpxapi": "dmxapi-2", "shubiaobiao-t": "shubiaobiao（CUHKSZ，老师账户"}
# Per-model routing (all CUHKSZ resources). GLM-4.7 on Zhipu official = the paper's platform and settings.
# Claude: apilio and dmxapi's plain id inject a coding-agent system prompt; dmxapi "-ssvip" is clean (checked 2026-10-05).
# Routes below were checked on 2026-10-07 ("Say OK." prompt_tokens <= 15).
# 2026-10-08: dmxapi has no balance. A relay only forwards, so any route that adds no prompt text is equivalent;
# generate() discards and retries every response whose prompt_tokens exceed what our own text accounts for.
# Checked 2026-10-08 with repeated calls: bailian glm-4.7 12/12 clean, apilio-claude Claude 24/24 clean,
# shubiaobiao gpt-5.6-terra clean in about 60% of calls (the rest are discarded). Gemini has no other working route.
# 2026-10-08 evening: dmxapi works again with the key in section dmxapi-2; all five models below were
# clean there in repeated calls. apilio-claude ran out of balance, shubiaobiao adds prompt text to
# about 55% of gpt-5.6-terra calls, Bailian glm-4.7 aborted 16 of 24 runs.
# 2026-10-09: everything that shubiaobiao serves cleanly runs there (dmxapi and apilio have no balance).
# gpt-5.6-terra uses the teacher's shubiaobiao key: 24/24 calls clean, Yilin's key gets added text on half of them.
# 2026-10-09 night: apilio topped up, Claude runs there (12/12 calls clean); GLM on dmxapi; the rest on shubiaobiao.
MODEL_PLATFORM = {"claude-sonnet-4-6": "apilio-claude", "claude-opus-4-6": "apilio-claude", "glm-4.7": "zhipu",
                  "gpt-5.6-terra": "shubiaobiao-t", "gemini-2.5-pro": "shubiaobiao"}
# Author, 2026-10-09: use up Yilin's shubiaobiao key first, then continue on the teacher's key of the same site.
FALLBACK = {"shubiaobiao": "shubiaobiao-t"}
_SWITCHED = {}  # platform -> fallback platform, for the whole process
_SWITCH_LOCK = threading.Lock()
_LIMIT_CHECK = {}
# Relay-side channel outages: the request never reached a model, so waiting and asking again is safe.
TRANSIENT_MARKS = ("error code: 301", "error code: 500", "error code: 502", "error code: 503", "error code: 504",
                   "no available channel", "timed out", "connection error")
MAX_TRANSIENT = 60  # up to about 50 minutes of waiting per call
QUOTA_MARKS = ("insufficient", "额度不足", "配额不足", "余额不足", "预扣费", "剩余额度", "额度已用尽",
               "quota is not enough", "invalid token", "无效的令牌")


# Optional per-process routing override, e.g. MODEL_PLATFORM_OVERRIDE="gemini-2.5-pro=shubiaobiao"
for _kv in os.environ.get("MODEL_PLATFORM_OVERRIDE", "").split(","):
    if "=" in _kv:
        MODEL_PLATFORM[_kv.split("=")[0].strip()] = _kv.split("=")[1].strip()


# Characters per prompt token, measured on the decision prompt (2026-10-08).
CHARS_PER_TOKEN = {"gpt": 3.16, "o3": 3.16, "claude": 2.81, "qwen": 2.90, "glm": 3.11, "gemini": 2.78,
                   "deepseek": 3.12}
MAX_DISCARDS_PER_CALL = 12
_ROUTE_STATS = {}  # (platform, api model) -> [discarded, accepted]
_ROUTE_LOCK = threading.Lock()
_AUDIT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "token_audit.tsv")


def expected_prompt_tokens(model, messages):
    """Upper bound on prompt_tokens for the text we send; more than this means the relay added text."""
    chars = sum(len(m.get("content") or "") for m in messages)
    cpt = next((v for k, v in CHARS_PER_TOKEN.items() if k in model.lower()), 2.75)
    return chars / cpt * 1.10 + 40


def route_stats():
    """{route: (discarded, accepted)} for routes that had at least one discarded response."""
    with _ROUTE_LOCK:
        return {f"{p}/{m}": tuple(v) for (p, m), v in _ROUTE_STATS.items() if v[0]}


def credentials(platform=PLATFORM):
    if platform in SECTION:
        return read_section(SECTION[platform])
    keys = API_KEY_MAP.get(platform)
    return BASE_URL_MAP[platform], (keys[0] if isinstance(keys, list) else keys)


def _check_key_limit(platform):
    """Switch ahead of time when the key's own limit is used up (looked up at most every 5 minutes)."""
    if platform not in FALLBACK or platform in _SWITCHED or time.time() - _LIMIT_CHECK.get(platform, 0) < 300:
        return
    _LIMIT_CHECK[platform] = time.time()
    try:
        import requests
        url, key = credentials(platform)
        h = {"Authorization": f"Bearer {key}"}
        root = url.rstrip("/") + "/dashboard/billing/"
        used = (requests.get(root + "usage", headers=h, timeout=20).json().get("total_usage") or 0) / 100.0
        limit = requests.get(root + "subscription", headers=h, timeout=20).json().get("hard_limit_usd") or 0
        if 0 < limit < 1e7 and used >= limit - 3:
            with _SWITCH_LOCK:
                if platform not in _SWITCHED:
                    _SWITCHED[platform] = FALLBACK[platform]
                    print(f"SWITCHED {platform} -> {FALLBACK[platform]}: key used {used:.0f} of {limit:.0f}", flush=True)
    except Exception:
        pass


def account_usage_usd(platform=PLATFORM):
    """Cumulative usage reported by the relay's billing endpoint, in USD."""
    import requests
    url, key = credentials(platform)
    r = requests.get(url.rstrip("/") + "/dashboard/billing/usage", headers={"Authorization": f"Bearer {key}"},
                     timeout=30)
    return (r.json().get("total_usage") or 0) / 100.0


def estimate_cost_usd(model, prompt_tokens, completion_tokens):
    ratio, comp = PRICE_RATIOS.get(model, (1.0, 4))
    return 2 * ratio * (prompt_tokens + comp * completion_tokens) / 1e6


def _extra_body(platform, model):
    m = model.lower()
    for (plat, part), body in PLATFORM_EXTRA_BODY.items():
        if plat == platform and part in m:
            return dict(body)
    return {}


class LLM:
    def __init__(self, model_name, platform=PLATFORM, api_key=None, key_start_index=0):
        self.model_name = model_name
        platform = MODEL_PLATFORM.get(model_name, platform)
        self.platform = platform
        self.api_model = API_MODEL.get((platform, model_name), model_name)
        self.extra_body = _extra_body(platform, model_name)
        _check_key_limit(platform)
        self._connect(_SWITCHED.get(platform, platform))
        self.max_tokens = MODEL_MAX_TOKENS.get(model_name, DEFAULT_MAX_TOKENS)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.n_calls = 0
        self.discarded_calls = 0
        self.discarded_prompt_tokens = 0
        self._lock = threading.Lock()

    def _connect(self, platform):
        url, key = credentials(platform)
        if not key:
            raise ValueError(f"No API key for platform {platform}")
        self.client = OpenAI(api_key=key, base_url=url, timeout=120)
        self.platform = platform

    def _switch(self, reason):
        """Continue on the fallback key of this platform; False when there is none."""
        fb = _SWITCHED.get(self.platform) or FALLBACK.get(self.platform)
        if not fb:
            return False
        with _SWITCH_LOCK:
            if self.platform not in _SWITCHED:
                _SWITCHED[self.platform] = fb
                print(f"SWITCHED {self.platform} -> {fb}: {str(reason)[:140]}", flush=True)
        self._connect(fb)
        return True

    def generate(self, prompt, temperature=0, max_tokens=None):  # default 4096 as in the original utils.LLM
        max_tokens = max_tokens or self.max_tokens
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        limit = expected_prompt_tokens(self.model_name, messages)
        route = (self.platform, self.api_model)
        last_err, attempt, discarded, transient = None, 0, 0, 0
        while attempt < MAX_API_ATTEMPTS:
            c = None
            if self.platform in _SWITCHED:  # another thread already moved this platform to its fallback key
                self._connect(_SWITCHED[self.platform])
                route = (self.platform, self.api_model)
            try:
                kwargs = dict(model=self.api_model, messages=messages, temperature=temperature,
                              max_tokens=max_tokens)
                if self.extra_body:
                    kwargs["extra_body"] = self.extra_body
                c = self.client.chat.completions.create(**kwargs)
            except Exception as e:  # network / rate limit / server errors
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                msg = str(e).lower()
                # Only our own key/quota problems are fatal; relay upstream-channel errors (e.g. a deactivated
                # upstream account) are transient and get retried.
                if any(s in msg for s in QUOTA_MARKS):
                    if self._switch(last_err):
                        route = (self.platform, self.api_model)
                        continue
                    raise FatalAPIError(last_err) from e
                if any(t in msg for t in TRANSIENT_MARKS) and transient < MAX_TRANSIENT:
                    transient += 1
                    time.sleep(min(60, 3 * transient))
                    continue
            if c is not None:
                pt = (c.usage.prompt_tokens or 0) if c.usage else 0
                if pt > limit:  # the relay prepended text we did not send: drop the response and ask again
                    discarded += 1
                    with _ROUTE_LOCK:
                        st = _ROUTE_STATS.setdefault(route, [0, 0])
                        st[0] += 1
                        d, a = st
                    with self._lock:
                        self.discarded_calls += 1
                        self.discarded_prompt_tokens += pt
                    if (d >= 20 and d > 3 * a) or discarded > MAX_DISCARDS_PER_CALL:
                        raise FatalAPIError(f"{route} adds prompt text to most calls: prompt_tokens={pt}, our text "
                                            f"accounts for at most {int(limit)} ({d} discarded, {a} accepted)")
                    continue
                with _ROUTE_LOCK:
                    _ROUTE_STATS.setdefault(route, [0, 0])[1] += 1
                    try:
                        with open(_AUDIT_PATH, "a") as _f:
                            _f.write(f"{self.platform}\t{self.api_model}\t{sum(len(m.get('content') or '') for m in messages)}\t{pt}\n")
                    except OSError:
                        pass
                with self._lock:
                    self.n_calls += 1
                    if c.usage:
                        self.prompt_tokens += pt
                        self.completion_tokens += c.usage.completion_tokens or 0
                text = c.choices[0].message.content if c.choices else None
                if text:
                    return text
                last_err = "empty content"
            attempt += 1
            # rate limits (429) need patience; other errors use short exponential backoff
            time.sleep(min(60, 10 * attempt) if "429" in str(last_err) else min(30, 2 ** (attempt - 1)))
        raise RuntimeError(f"LLM call failed after {MAX_API_ATTEMPTS} attempts: {last_err}")
