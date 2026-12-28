"""Bounded native-reasoning API adapter. No credentials in request records."""
from pathlib import Path
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
import threading
import time
import httpx
from openai import OpenAI

PLATFORM = 'local'
BASE_URL = __import__("os").environ.get("LLM_BASE_URL", "")
API_MODEL = 'deepseek-reasoner'
MAX_OUTPUT_TOKENS = 32768
MAX_REQUESTS = 20000
_budget_lock = threading.Lock()
_requests = 0
_fatal = None

class FatalAPIError(RuntimeError):
    pass

def account_usage_usd(platform=PLATFORM): return float('nan')
def estimate_cost_usd(model, prompt_tokens, completion_tokens): return float('nan')
def now(): return datetime.now(timezone.utc).isoformat()

class LLM:
    def __init__(self, model_name, platform=PLATFORM, api_key=None, key_start_index=0):
        key = api_key or os.environ.get('DEEPSEEK_API_KEY')
        if not key: raise FatalAPIError('Missing API credential')
        self.model_name, self.platform, self.api_model = model_name, platform, API_MODEL
        self.client = OpenAI(api_key=key, base_url=BASE_URL, max_retries=0,
            http_client=httpx.Client(timeout=httpx.Timeout(240, connect=20), trust_env=False, follow_redirects=False))
        self.n_calls = self.prompt_tokens = self.completion_tokens = self.reasoning_tokens = 0
        self.audit_dir = None
        self.sequence = 0

    def generate(self, prompt, temperature=0, max_tokens=4096):
        global _requests, _fatal
        # The legacy engine's Qwen arguments do not configure this reasoning model.
        # No Qwen-specific thinking flag or unsupported sampling parameter is sent.
        messages = [{'role':'user', 'content':prompt}] if isinstance(prompt,str) else prompt
        for attempt in range(3):
            with _budget_lock:
                if _fatal: raise FatalAPIError(_fatal)
                if _requests >= MAX_REQUESTS: raise FatalAPIError('Batch request ceiling reached')
                _requests += 1
            self.sequence += 1
            record = dict(sequence=self.sequence, attempt=attempt+1, started_at=now(),
                requested_model=API_MODEL, max_tokens=MAX_OUTPUT_TOKENS,
                prompt_sha256=hashlib.sha256(json.dumps(messages,ensure_ascii=False).encode()).hexdigest())
            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(model=API_MODEL, messages=messages,
                    max_tokens=MAX_OUTPUT_TOKENS)
                self.n_calls += 1
                record['response'] = response.model_dump(mode='json')
                if response.usage:
                    self.prompt_tokens += response.usage.prompt_tokens or 0
                    self.completion_tokens += response.usage.completion_tokens or 0
                    details = getattr(response.usage,'completion_tokens_details',None)
                    self.reasoning_tokens += (getattr(details,'reasoning_tokens',0) or 0) if details else 0
                if not response.choices: raise FatalAPIError('Response has no choices')
                choice = response.choices[0]
                if choice.finish_reason != 'stop':
                    raise FatalAPIError('Non-complete response: '+str(choice.finish_reason))
                if not choice.message.content: raise FatalAPIError('Response has no final content')
                return choice.message.content
            except FatalAPIError:
                raise
            except Exception as exc:
                code = getattr(exc,'status_code',None)
                record['error'] = dict(type=type(exc).__name__,http_status=code)
                if code in (400,401,402,403,404):
                    with _budget_lock: _fatal = 'API rejected request: HTTP '+str(code)
                    raise FatalAPIError(_fatal) from None
                if attempt == 2: raise FatalAPIError('API transport retries exhausted: '+type(exc).__name__) from None
                time.sleep((5,15)[attempt])
            finally:
                record.update(ended_at=now(),elapsed_seconds=time.monotonic()-started)
                if self.audit_dir:
                    self.audit_dir.mkdir(parents=True,exist_ok=True)
                    target = self.audit_dir / f'{self.sequence:06d}.json.gz'
                    if target.exists(): raise FatalAPIError('Refusing to overwrite an API record')
                    with gzip.open(target,'wt',encoding='utf-8') as f: json.dump(record,f,ensure_ascii=False)
