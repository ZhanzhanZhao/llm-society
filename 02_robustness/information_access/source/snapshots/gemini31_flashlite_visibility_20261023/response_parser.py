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

