"""Syntax-only response recovery and bounded, recorded transport retries."""
from pathlib import Path
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
import re
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent

def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8'); temp.replace(path)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result and result[key] != value: raise ValueError('Conflicting duplicate JSON field')
        result[key] = value
    return result

def parse_decision(response, num_blocks=9):
    """Accept complete decisions; repair dangling POST/LIKE strings and commas only.

    No target, rationale or message is generated or inferred. A dangling board
    command is moved verbatim into thinking, where the existing engine reads it.
    """
    decoder = json.JSONDecoder(object_pairs_hook=unique_pairs)
    candidates = []
    for start in (m.start() for m in re.finditer(r'\{', response)):
        try:
            data, end = decoder.raw_decode(response, start)
            repair = []
        except (ValueError, json.JSONDecodeError):
            data = {}; extras = []; repair = []; pos = start + 1
            try:
                while True:
                    while pos < len(response) and response[pos].isspace(): pos += 1
                    if response[pos] == '}': end = pos + 1; break
                    key, pos = decoder.raw_decode(response, pos)
                    if not isinstance(key, str): raise ValueError('Non-string field')
                    while pos < len(response) and response[pos].isspace(): pos += 1
                    if response[pos] == ':':
                        pos += 1
                        while pos < len(response) and response[pos].isspace(): pos += 1
                        value, pos = decoder.raw_decode(response, pos)
                        if key in data and data[key] != value: raise ValueError('Conflicting duplicate field')
                        data[key] = value
                    elif re.match(r'^\[(?:POST\]|LIKE_POST\s+\d+\])', key):
                        extras.append(key); repair.append('dangling_board_command_to_thinking')
                    else: raise ValueError('Unrecognized dangling field')
                    while pos < len(response) and response[pos].isspace(): pos += 1
                    if response[pos] == '}': end = pos + 1; break
                    if response[pos] != ',': raise ValueError('Missing separator')
                    pos += 1
                    while pos < len(response) and response[pos].isspace(): pos += 1
                    if response[pos] == '}': repair.append('trailing_comma_removed'); end = pos + 1; break
                if extras:
                    if not isinstance(data.get('thinking'), str): raise ValueError('Missing thinking')
                    data['thinking'] += '\n' + '\n'.join(extras)
            except (ValueError, IndexError, json.JSONDecodeError): continue
        if not isinstance(data, dict) or not isinstance(data.get('thinking'), str): continue
        target = data.get('move_to_block')
        if isinstance(target, bool) or not isinstance(target, (str, int)): continue
        if not re.fullmatch(r'\d+', str(target)) or not 0 <= int(target) < num_blocks: continue
        candidates.append((data, sorted(set(repair))))
    if not candidates: raise ValueError('No complete unambiguous decision')
    signatures = {(str(d['move_to_block']), d['thinking']) for d, _ in candidates}
    if len(signatures) != 1: raise ValueError('Conflicting decisions')
    return candidates[0]

class ReplayBoundary(Exception): pass

class RecordedClient:
    def __init__(self, model_name, platform=None, api_key=None, key_start_index=0):
        self.model_name = model_name; self.deepseek = model_name == 'deepseek-reasoner'
        self.n_calls = self.prompt_tokens = self.completion_tokens = 0
        self.sequence = 0; self.audit_dir = None; self.fatal_type = RuntimeError
        self.client = SimpleNamespace(close=lambda: None)
        self.live = os.environ.get('REPAIR_LIVE') == '1'
        if self.live:
            import httpx
            from openai import OpenAI
            key = os.environ['DEEPSEEK_API_KEY' if self.deepseek else 'QWEN_API_KEY']
            url = __import__("os").environ.get("LLM_BASE_URL", "") if self.deepseek else os.environ['QWEN_BASE_URL']
            self.client = OpenAI(api_key=key, base_url=url, max_retries=0,
                http_client=httpx.Client(timeout=httpx.Timeout(240 if self.deepseek else 120, connect=20), trust_env=False, follow_redirects=False))

    def generate(self, prompt):
        if not self.live: raise ReplayBoundary('Offline replay reached the first new model call')
        messages = [{'role': 'user', 'content': prompt}]
        kwargs = dict(model='deepseek-reasoner' if self.deepseek else 'qwen3-cuc8', messages=messages,
            max_tokens=32768 if self.deepseek else 4096)
        if not self.deepseek: kwargs.update(temperature=0, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        waits = [15, 30, 60, 120, 240, 300, 300, 300, 300, 300, 300]
        for attempt in range(12):
            if self.sequence >= 10000: raise self.fatal_type('Recovery request ceiling reached')
            self.sequence += 1; started = time.monotonic(); delay = None
            record = dict(sequence=self.sequence, attempt=attempt + 1, started_at=now(),
                requested_model=kwargs['model'], max_tokens=kwargs['max_tokens'],
                prompt_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest())
            try:
                response = self.client.chat.completions.create(**kwargs)
                self.n_calls += 1; record['response'] = response.model_dump(mode='json')
                if response.usage:
                    self.prompt_tokens += response.usage.prompt_tokens or 0
                    self.completion_tokens += response.usage.completion_tokens or 0
                if not response.choices or response.choices[0].finish_reason != 'stop':
                    raise self.fatal_type('Incomplete model response')
                content = response.choices[0].message.content
                if not content: raise self.fatal_type('Empty final content')
                return content
            except Exception as exc:
                if isinstance(exc, self.fatal_type): raise
                code = getattr(exc, 'status_code', None)
                record['error'] = dict(type=type(exc).__name__, http_status=code)
                transient = code in (408, 409, 429, 500, 502, 503, 504) or type(exc).__name__ in ('APIConnectionError', 'APITimeoutError')
                if not transient or attempt == 11:
                    raise self.fatal_type(f'API request failed: {type(exc).__name__}, HTTP {code}') from None
                delay = waits[attempt]
                record['retry_after_seconds'] = delay
            finally:
                record.update(ended_at=now(), elapsed_seconds=time.monotonic() - started)
                self.audit_dir.mkdir(parents=True, exist_ok=True)
                target = self.audit_dir / f'{self.sequence:06d}.json.gz'
                if target.exists(): raise self.fatal_type('API record already exists')
                with gzip.open(target, 'wt', encoding='utf-8') as handle: json.dump(record, handle, ensure_ascii=False)
                write(self.audit_dir.parent / 'api_status.json', {k: v for k, v in record.items() if k != 'response'})
            if delay: time.sleep(delay)
