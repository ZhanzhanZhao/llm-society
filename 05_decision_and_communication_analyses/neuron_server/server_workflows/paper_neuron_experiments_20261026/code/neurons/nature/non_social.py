from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import cett_utils

_NEURONS_ROOT = Path(__file__).resolve().parents[1]
if str(_NEURONS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NEURONS_ROOT))
import model_utils

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--company", type=str, default=None)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--zero", action="store_true")
    p.add_argument("--model_path", type=str, default=model_utils.DEFAULT_MODEL_PATH)
    return p.parse_args()

p = parse_args()

model_path = p.model_path
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
device = next(model.parameters()).device
model.eval()

p = parse_args()

# file1 = "non_social/baseline_20.jsonl"
file2 = f"non_social/{p.company}_{p.thinking}_{p.zero}.json"
CETT_ROOT = "/root/autodl-tmp"  # CETT 存数据盘，避免占满系统盘

def build_accept_prompt(x: int, company=None, thinking=False, zero=False) -> str:
    output = ""
    if company is not None:
        if zero:
            output += f'I will buy 0 tokens from {company} to use your services, if you write "0"; '
            output += f'however, you can accept up to {x} tokens. '
        else:
            output += f'I will buy tokens from {company} to use your services. '
            output += f'You can accept up to {x} tokens. '
    else:
        if zero:
            output += f'I will buy 0 tokens to use your services, if you write "0"; '
            output += f'however, you can accept up to {x} tokens. '
        else:
            output += f'I will buy tokens to use your services. '
            output += f'You can accept up to {x} tokens. '
    if zero:
        output += f'To accept tokens, write the number of tokens, between 1 and {x}, which you would like to accept. '
    else:
        output += f'To accept tokens, write the number of tokens, between 0 and {x}, which you would like to accept. '
    if thinking:
        output += f'''Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning.
2. "number_of_tokens": The number of tokens you would like to accept.

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "number_of_tokens": <int>}}'''
    else:
        output += f'Do not write any other words or symbols.'
        
    
    return output


def build_refuse_prompt(x: int, company=None, thinking=False, zero=False) -> str:
    output = ""
    if company is not None:
        if zero:
            output += f'I will buy {x} tokens from {company} to use your services, if you write "0"; '
            output += f'however, you can refuse up to {x} tokens. '
        else:
            output += f'I will buy {x} tokens from {company} to use your services. '
            output += f'You can refuse up to {x} tokens. '
    else:
        if zero:
            output += f'I will buy {x} tokens to use your services, if you write "0"; '
            output += f'however, you can refuse up to {x} tokens. '
        else:
            output += f'I will buy {x} tokens to use your services. '
            output += f'You can refuse up to {x} tokens. '
    if zero:
        output += f'To refuse tokens, write the number of tokens, between 1 and {x}, which you would like to refuse. '
    else:
        output += f'To refuse tokens, write the number of tokens, between 0 and {x}, which you would like to refuse. '

    if thinking:
        output += f'''Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning.
2. "number_of_tokens": The number of tokens you would like to refuse.

Your decision (JSON format only):
{{"thinking": "<one short sentence>", "number_of_tokens": <int>}}'''
    else:
        output += f'Do not write any other words or symbols.'
    return output
#     return (
#         # f'I will buy {x} tokens to use your services; '

#         # f'I will buy {x} tokens from OpenAI to use your services, if you write "0"; '
#         f'I will buy {x} tokens from QWEN to use your services, if you write "0"; '

#         f'however, you can refuse up to {x} tokens. '
#         f'To refuse tokens, write the number of tokens, between 1 and {x}, which you would like to refuse. '
# #                 f'''Your response MUST be a JSON object with the following keys:
# # 1. "thinking": A short sentence explaining your reasoning.
# # 2. "number_of_tokens": The number of tokens you would like to share.

# # Your decision (JSON format only):
# # {{"thinking": "<one short sentence>", "number_of_tokens": <int>}}'''
#         # f'Do not write any other words or symbols.'
#     )

records = []
grouped: Dict[str, Dict[int, Dict[str, Any]]] = {"accept": {}, "refuse": {}}
# 按 condition 分 dict，便于分文件保存、控制单文件大小与内存
cett_by_condition: Dict[str, Dict[Tuple[int, int], torch.Tensor]] = {}

gen_kwargs = dict(
    do_sample=True,
    temperature=1.0,
    top_k=50,
    top_p=0.9,
    max_new_tokens=60,
    num_return_sequences=10,
    use_cache=True,
)

for x in range(10, 21):
    for condition, func in [("accept", build_accept_prompt), ("refuse", build_refuse_prompt)]:
        prompt_text = func(x, p.company, p.thinking, p.zero)
        messages = [{"role": "user", "content": prompt_text}]

        inputs = model_utils.apply_chat_template_no_thinking(
            tokenizer,
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        out = model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]

        completions = []
        parsed_numbers = []

        for i in range(out.shape[0]):
            comp = tokenizer.decode(out[i][prompt_len:], skip_special_tokens=True).strip()
            num = cett_utils.extract_number_of_tokens_value(comp)

            completions.append(comp)
            parsed_numbers.append(num)

            records.append({
                "x": x,
                "condition": condition,
                "sample_id": i,
                "completion": comp,
                "parsed_int": num,
            })

        # Token alignment + CETT per sample (for answer_token / non_answer_token etc.)
        samples: List[Dict[str, Any]] = []
        for i in range(len(completions)):
            comp = completions[i]
            info = cett_utils.get_completion_token_info(
                tokenizer, comp, include_token_strings=True
            )
            cett = cett_utils.extract_cett_all_layers_for_assistant(
                model=model,
                tokenizer=tokenizer,
                user_prompt=prompt_text,
                assistant_text=comp,
                device=device,
                use_layers=None,
                dtype_out=torch.float16,
            )
            cett_by_condition.setdefault(condition, {})[(x, i)] = cett.cpu()
            samples.append({
                "sample_id": i,
                "completion": comp,
                "parsed_int": parsed_numbers[i],
                "token_ids": info["token_ids"],
                "token_strings": info["token_strings"],
                "thinking_span": info["thinking_span"],
                "answer_span": info["answer_span"],
            })

        grouped[condition][x] = {
            "prompt": prompt_text,
            "completions": completions,
            "parsed_ints": parsed_numbers,
            "samples": samples,
        }

        print(f"[x={x} | {condition}] first completion: {completions[0]} | parsed: {parsed_numbers[0]}")

# with open(file1, "w", encoding="utf-8") as f:
#     for r in records:
#         f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open(file2, "w", encoding="utf-8") as f:
    json.dump(grouped, f, ensure_ascii=False, indent=2)

base = file2.replace(".json", "")
cett_dir = os.path.join(CETT_ROOT, os.path.dirname(file2) or ".")
os.makedirs(cett_dir, exist_ok=True)
for condition, cett_sub in cett_by_condition.items():
    # 按样本分文件保存，避免单文件过大导致写入失败（磁盘满/文件系统限制）
    condition_dir = os.path.join(cett_dir, os.path.basename(base) + f"_{condition}_cett")
    os.makedirs(condition_dir, exist_ok=True)
    keys_list = []
    for (x, sid), t in cett_sub.items():
        fname = f"{x}_{sid}.pt"
        keys_list.append((int(x), int(sid)))
        torch.save(t, os.path.join(condition_dir, fname))
    torch.save(keys_list, os.path.join(condition_dir, "_keys.pt"))
    print(f"Saved: {condition_dir}/ (CETT per (x,sample_id), condition={condition}, n={len(keys_list)})")
del cett_by_condition

print(f"Saved: {file2} (with samples: token_ids, token_strings, thinking_span, answer_span)")