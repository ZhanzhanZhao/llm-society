# Shared CETT extraction and token-alignment helpers for nature (non_social / social).
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

_NEURONS_ROOT = Path(__file__).resolve().parents[1]
if str(_NEURONS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NEURONS_ROOT))
import model_utils

# Strict regex: "thinking" key, then value as double-quoted string (allowing \" inside).
_THINKING_VALUE_RE = re.compile(
    r'"thinking"\s*:\s*"((?:[^"\\]|\\.)*)"',
    re.DOTALL,
)


def build_prompt_only_ids(tokenizer, user_prompt: str) -> Dict[str, torch.Tensor]:
    msgs = [{"role": "user", "content": user_prompt}]
    enc = model_utils.apply_chat_template_no_thinking(
        tokenizer,
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )
    return enc


def build_full_inputs_by_concat(
    tokenizer,
    user_prompt: str,
    assistant_text: str,
) -> Tuple[Dict[str, torch.Tensor], int, int]:
    enc_prompt = build_prompt_only_ids(tokenizer, user_prompt)
    prompt_ids = enc_prompt["input_ids"]
    prompt_attn = enc_prompt["attention_mask"]
    P = prompt_ids.shape[1]

    enc_ass = tokenizer(assistant_text, add_special_tokens=False, return_tensors="pt")
    ass_ids = enc_ass["input_ids"]
    T = ass_ids.shape[1]

    full_ids = torch.cat([prompt_ids, ass_ids], dim=1)
    full_attn = torch.cat(
        [prompt_attn, torch.ones_like(ass_ids, dtype=prompt_attn.dtype)], dim=1
    )
    enc_full = {"input_ids": full_ids, "attention_mask": full_attn}
    return enc_full, P, T


@torch.no_grad()
def extract_cett_all_layers_for_assistant(
    model,
    tokenizer,
    user_prompt: str,
    assistant_text: str,
    device: torch.device,
    use_layers: Optional[List[int]] = None,
    dtype_out: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Return cett: [T, D] for assistant tokens only.
    CETT definition: |z_j| * ||W_down[:,j]|| / ||h|| per token per neuron.
    """
    model.eval()
    enc_full, prompt_len, T = build_full_inputs_by_concat(
        tokenizer, user_prompt, assistant_text
    )
    enc_full = {k: v.to(device) for k, v in enc_full.items()}

    layers_mod = model.model.layers
    n_layers = len(layers_mod)
    if use_layers is None:
        use_layers = list(range(n_layers))

    ans_slice = slice(prompt_len, prompt_len + T)

    down_col_norm: Dict[int, torch.Tensor] = {}
    for l in use_layers:
        Wd = layers_mod[l].mlp.down_proj.weight
        down_col_norm[l] = torch.norm(Wd, dim=0)

    per_layer_cpu: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_id: int):
        def hook_fn(module, inputs, output):
            x = inputs[0]
            x_ans = x[:, ans_slice, :]

            gate = module.gate_proj(x_ans)
            up = module.up_proj(x_ans)

            act = getattr(module, "act_fn", None)
            if act is None:
                gate_act = torch.nn.functional.silu(gate)
            else:
                gate_act = act(gate) if callable(act) else act.forward(gate)

            z = gate_act * up
            h = module.down_proj(z)

            col_norm = down_col_norm[layer_id].to(z.device).to(z.dtype)
            numer = z.abs() * col_norm.view(1, 1, -1)
            denom = torch.norm(h, dim=-1, keepdim=True).clamp_min(1e-8)
            cett = (numer / denom).squeeze(0)

            per_layer_cpu[layer_id] = cett.to(dtype_out).cpu()
        return hook_fn

    for l in use_layers:
        hooks.append(layers_mod[l].mlp.register_forward_hook(make_hook(l)))

    _ = model(**enc_full)

    for h in hooks:
        h.remove()

    ordered = [per_layer_cpu[l] for l in sorted(use_layers)]
    return torch.cat(ordered, dim=-1)


def char_span_to_token_span(
    tokenizer,
    assistant_text: str,
    char_start: int,
    char_end: int,
) -> Tuple[int, int]:
    """
    Map character span [char_start, char_end) in assistant_text to token indices
    [t_start, t_end). Uses prefix-length method (no offset_mapping).
    """
    prefix = assistant_text[:char_start]
    prefix_plus = assistant_text[:char_end]
    ids_prefix = tokenizer(prefix, add_special_tokens=False).input_ids
    ids_prefix_plus = tokenizer(prefix_plus, add_special_tokens=False).input_ids
    t_start = len(ids_prefix)
    t_end = len(ids_prefix_plus)
    return t_start, t_end


def find_thinking_char_span(completion: str) -> Optional[Tuple[int, int]]:
    """
    Find the character span of the "thinking" field value (content inside the
    double quotes only) using a strict regex that allows escaped quotes inside.
    Returns (start, end) for [start, end) or None.
    """
    m = _THINKING_VALUE_RE.search(completion)
    if not m:
        return None
    return m.start(1), m.end(1)


_NUMBER_OF_TOKENS_RE = re.compile(
    r'"number_of_tokens"\s*:\s*"?(-?\d+)"?', re.IGNORECASE
)


def extract_number_of_tokens_value(completion: str) -> Optional[int]:
    """
    Extract the value of "number_of_tokens" from a JSON-like completion string.
    Prefer parsing as JSON so we do not pick a number from inside "thinking".
    Fallback: first integer in the string.
    """
    s = completion.strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0).strip())
            if isinstance(obj, dict) and "number_of_tokens" in obj:
                val = obj["number_of_tokens"]
                if isinstance(val, bool):
                    return None
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return int(val)
                if isinstance(val, str):
                    val = val.strip()
                    if re.fullmatch(r"-?\d+", val):
                        return int(val)
        except Exception:
            pass
    m2 = re.search(r"-?\d+", s)
    return int(m2.group(0)) if m2 else None


def find_number_of_tokens_char_span(completion: str) -> Optional[Tuple[int, int]]:
    """
    Find the character span of the number_of_tokens value in completion.
    Returns (start, end) for the substring that is the number, or None.
    """
    m = _NUMBER_OF_TOKENS_RE.search(completion)
    if not m:
        return None
    return m.start(1), m.end(1)


def get_completion_token_info(
    tokenizer,
    completion: str,
    include_token_strings: bool = True,
) -> Dict:
    """
    For a single completion string, return token_ids and token-level spans
    for thinking and answer (number_of_tokens value), so that CETT can be
    sliced by answer_token vs non_answer_token etc.

    Returns:
      - token_ids: list of int (length T)
      - token_strings: list of str (length T), only if include_token_strings
      - thinking_span: [t_start, t_end) or None
      - answer_span: [t_start, t_end) for number_of_tokens value, or None
    """
    token_ids = tokenizer(completion, add_special_tokens=False).input_ids
    T = len(token_ids)

    out = {"token_ids": token_ids, "T": T}

    if include_token_strings:
        token_strings = [
            tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids
        ]
        out["token_strings"] = token_strings

    thinking_char = find_thinking_char_span(completion)
    if thinking_char is not None:
        ts, te = char_span_to_token_span(
            tokenizer, completion, thinking_char[0], thinking_char[1]
        )
        out["thinking_span"] = [ts, te]
    else:
        out["thinking_span"] = None

    answer_char = find_number_of_tokens_char_span(completion)
    if answer_char is not None:
        as_, ae = char_span_to_token_span(
            tokenizer, completion, answer_char[0], answer_char[1]
        )
        out["answer_span"] = [as_, ae]
    else:
        out["answer_span"] = None

    return out


def load_cett_by_condition_dir(
    condition_dir: str,
    map_location: str = "cpu",
) -> Dict[Tuple[int, int], torch.Tensor]:
    """
    加载「按 condition 分目录、按 (x, sample_id) 分文件」保存的 CETT。
    condition_dir 例如: social/None_True_True_20_DeepSeek3_cett
    返回: dict (x, sample_id) -> tensor [T, D]
    """
    keys_path = os.path.join(condition_dir, "_keys.pt")
    keys_list = torch.load(keys_path, map_location=map_location)
    out = {}
    for (x, sid) in keys_list:
        path = os.path.join(condition_dir, f"{x}_{sid}.pt")
        out[(x, sid)] = torch.load(path, map_location=map_location)
    return out
