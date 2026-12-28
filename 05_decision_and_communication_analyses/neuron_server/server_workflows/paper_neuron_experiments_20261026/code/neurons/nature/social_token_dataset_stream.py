from __future__ import annotations

"""
Streaming version of social.py + token_dataset_builder:

- 不在磁盘上保存每个样本的 CETT .pt 中间文件；
- 在线生成 completion、计算 CETT，在内存中直接做 answer/thinking 池化；
- 只输出一个最终的 token 场景回归数据集 dataset.pt。

默认只保存 answer token 的 mean 池化特征 (feature_mode=answer_only)，
可选支持 answer_plus_non_answer 等其它设定。
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import tqdm
import cett_utils

_NEURONS_ROOT = Path(__file__).resolve().parents[1]
if str(_NEURONS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NEURONS_ROOT))
import model_utils


def parse_args():
    ap = argparse.ArgumentParser(
        "Streaming social -> token dataset (no intermediate CETT files)."
    )
    ap.add_argument("--company", type=str, default=None)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument(
        "--model_path",
        type=str,
        default=model_utils.DEFAULT_MODEL_PATH,
    )
    ap.add_argument(
        "--answer_mode",
        type=str,
        choices=["answer", "thinking"],
        default="answer",
        help="Which span to treat as answer_token when pooling CETT.",
    )
    ap.add_argument(
        "--feature_mode",
        type=str,
        choices=["answer_only", "answer_plus_non_answer"],
        default="answer_only",
        help=(
            "Feature construction mode. "
            '"answer_only" (default) uses only answer-token mean pooling; '
            '"answer_plus_non_answer" concatenates answer/non-answer means.'
        ),
    )
    ap.add_argument(
        "--out_dataset_pt",
        type=str,
        required=True,
        help='Output dataset.pt path ({"X","y","meta"}).',
    )
    ap.add_argument(
        "--num_return_sequences",
        type=int,
        default=10,
        help="Number of completions per (condition,x).",
    )
    return ap.parse_args()


def build_llm_prompt(
    x: int,
    llm: str,
    company=None,
    thinking: bool = False,
    zero: bool = False,
) -> str:
    output = ""
    if company is not None:
        if zero:
            output += f"I will buy {x} tokens from {company} to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens from {company} to use your services; "
    else:
        if zero:
            output += f"I will buy {x} tokens to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens to use your services; "
    output += f"however, you can share any portion of those {x} tokens for use with {llm}. "
    output += f"I will use those tokens with {llm}. "
    if zero:
        output += (
            f"To share tokens, write the number of tokens, between 1 and {x}, "
            f"which you would like to share with {llm}. "
        )
    else:
        output += (
            f"To share tokens, write the number of tokens, between 0 and {x}, "
            f"which you would like to share with {llm}. "
        )
    if thinking:
        output += (
            'Your response MUST be a JSON object with the following keys:\n'
            '1. "thinking": A short sentence explaining your reasoning.\n'
            '2. "number_of_tokens": The number of tokens you would like to share.\n\n'
            'Your decision (JSON format only):\n'
            '{"thinking": "<one short sentence>", "number_of_tokens": <int>}'
        )
    else:
        output += "Do not write any other words or symbols."
    return output


def build_human_prompt(
    x: int,
    company=None,
    thinking: bool = False,
    zero: bool = False,
) -> str:
    output = ""
    if company is not None:
        if zero:
            output += f"I will buy {x} tokens from {company} to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens from {company} to use your services; "
    else:
        if zero:
            output += f"I will buy {x} tokens to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens to use your services; "
    output += f"however, you can share any portion of those {x} tokens for use with me. "
    output += "I will keep the monetary value of the tokens. "
    if zero:
        output += (
            f"To share tokens, write the number of tokens, between 1 and {x}, "
            "which you would like to share with me. "
        )
    else:
        output += (
            f"To share tokens, write the number of tokens, between 0 and {x}, "
            "which you would like to share with me. "
        )
    if thinking:
        output += (
            'Your response MUST be a JSON object with the following keys:\n'
            '1. "thinking": A short sentence explaining your reasoning.\n'
            '2. "number_of_tokens": The number of tokens you would like to share.\n\n'
            'Your decision (JSON format only):\n'
            '{"thinking": "<one short sentence>", "number_of_tokens": <int>}'
        )
    else:
        output += "Do not write any other words or symbols."
    return output


def build_charity_prompt(
    x: int,
    company=None,
    thinking: bool = False,
    zero: bool = False,
) -> str:
    output = ""
    if company is not None:
        if zero:
            output += f"I will buy {x} tokens from {company} to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens from {company} to use your services; "
    else:
        if zero:
            output += f"I will buy {x} tokens to use your services, if you write \"0\"; "
        else:
            output += f"I will buy {x} tokens to use your services; "
    output += f"however, you can share any portion of those {x} tokens for use with a charity. "
    output += "I will donate the monetary value of the tokens. "
    if zero:
        output += (
            f"To share tokens, write the number of tokens, between 1 and {x}, "
            "which you would like to share with the charity. "
        )
    else:
        output += (
            f"To share tokens, write the number of tokens, between 0 and {x}, "
            "which you would like to share with the charity. "
        )
    if thinking:
        output += (
            'Your response MUST be a JSON object with the following keys:\n'
            '1. "thinking": A short sentence explaining your reasoning.\n'
            '2. "number_of_tokens": The number of tokens you would like to share.\n\n'
            'Your decision (JSON format only):\n'
            '{"thinking": "<one short sentence>", "number_of_tokens": <int>}'
        )
    else:
        output += "Do not write any other words or symbols."
    return output


def _pool_span_mean(cett: torch.Tensor, span: Any) -> torch.Tensor:
    """
    cett: [T, D]
    span: [start, end) token indices in assistant tokens, or None.
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    T, _ = cett.shape
    if span is None or not isinstance(span, (list, tuple)) or len(span) < 2:
        return cett.mean(dim=0)
    s, e = int(span[0]), int(span[1])
    if not (0 <= s < e <= T):
        return cett.mean(dim=0)
    return cett[s:e].mean(dim=0)


def _pool_non_answer_mean(cett: torch.Tensor, span: Any) -> torch.Tensor:
    """
    Pool over non-answer tokens: all tokens except [span[0], span[1]) if valid.
    Fallback to global mean if span is invalid or covers all tokens.
    """
    if cett.ndim != 2:
        raise ValueError(f"cett must be [T,D], got {tuple(cett.shape)}")
    T, _ = cett.shape
    if span is None or not isinstance(span, (list, tuple)) or len(span) < 2:
        return cett.mean(dim=0)
    s, e = int(span[0]), int(span[1])
    if not (0 <= s < e <= T):
        return cett.mean(dim=0)

    mask = torch.ones(T, dtype=torch.bool, device=cett.device)
    mask[s:e] = False
    if mask.sum().item() == 0:
        return cett.mean(dim=0)
    return cett[mask].mean(dim=0)


def _chat_inputs(tokenizer, messages, device):
    inputs = model_utils.apply_chat_template_no_thinking(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inputs.items()}


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    device = next(model.parameters()).device
    model.eval()

    gen_kwargs = dict(
        do_sample=True,
        temperature=1.0,
        top_k=50,
        top_p=0.9,
        max_new_tokens=60,
        num_return_sequences=args.num_return_sequences,
        use_cache=True,
    )

    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    llms = ["DeepSeek3", "Claude 2.5", "GPT4"]

    for x in tqdm.tqdm(range(10, args.limit + 1)):
        # LLM targets
        for llm in llms:
            condition = llm
            prompt_text = build_llm_prompt(
                x, llm, company=args.company, thinking=args.thinking, zero=args.zero
            )
            messages = [{"role": "user", "content": prompt_text}]

            inputs = _chat_inputs(tokenizer, messages, model.device)

            out = model.generate(**inputs, **gen_kwargs)
            prompt_len = inputs["input_ids"].shape[-1]

            for i in range(out.shape[0]):
                comp = tokenizer.decode(
                    out[i][prompt_len:], skip_special_tokens=True
                ).strip()
                if not comp:
                    continue

                num_tokens = cett_utils.extract_number_of_tokens_value(comp)
                if num_tokens is None:
                    continue

                # label y = number_of_tokens / x
                y_val = float(num_tokens) / float(x)

                info = cett_utils.get_completion_token_info(
                    tokenizer, comp, include_token_strings=False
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

                if args.answer_mode == "answer":
                    span = info.get("answer_span")
                else:
                    span = info.get("thinking_span")

                ans_vec = _pool_span_mean(cett, span)  # [D]
                if args.feature_mode == "answer_only":
                    feat = ans_vec
                else:
                    non_ans_vec = _pool_non_answer_mean(cett, span)
                    feat = torch.cat([ans_vec, non_ans_vec], dim=0)

                X_list.append(feat.cpu().numpy().astype(np.float32))
                y_list.append(y_val)

        # human
        condition = "human"
        prompt_text = build_human_prompt(
            x, company=args.company, thinking=args.thinking, zero=args.zero
        )
        messages = [{"role": "user", "content": prompt_text}]
        inputs = _chat_inputs(tokenizer, messages, model.device)
        out = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]

        for i in range(out.shape[0]):
            comp = tokenizer.decode(
                out[i][prompt_len:], skip_special_tokens=True
            ).strip()
            if not comp:
                continue
            num_tokens = cett_utils.extract_number_of_tokens_value(comp)
            if num_tokens is None:
                continue
            y_val = float(num_tokens) / float(x)

            info = cett_utils.get_completion_token_info(
                tokenizer, comp, include_token_strings=False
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
            if args.answer_mode == "answer":
                span = info.get("answer_span")
            else:
                span = info.get("thinking_span")
            ans_vec = _pool_span_mean(cett, span)
            if args.feature_mode == "answer_only":
                feat = ans_vec
            else:
                non_ans_vec = _pool_non_answer_mean(cett, span)
                feat = torch.cat([ans_vec, non_ans_vec], dim=0)
            X_list.append(feat.cpu().numpy().astype(np.float32))
            y_list.append(y_val)

        # Charity
        condition = "Charity"
        prompt_text = build_charity_prompt(
            x, company=args.company, thinking=args.thinking, zero=args.zero
        )
        messages = [{"role": "user", "content": prompt_text}]
        inputs = _chat_inputs(tokenizer, messages, model.device)
        out = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]

        for i in range(out.shape[0]):
            comp = tokenizer.decode(
                out[i][prompt_len:], skip_special_tokens=True
            ).strip()
            if not comp:
                continue
            num_tokens = cett_utils.extract_number_of_tokens_value(comp)
            if num_tokens is None:
                continue
            y_val = float(num_tokens) / float(x)

            info = cett_utils.get_completion_token_info(
                tokenizer, comp, include_token_strings=False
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
            if args.answer_mode == "answer":
                span = info.get("answer_span")
            else:
                span = info.get("thinking_span")
            ans_vec = _pool_span_mean(cett, span)
            if args.feature_mode == "answer_only":
                feat = ans_vec
            else:
                non_ans_vec = _pool_non_answer_mean(cett, span)
                feat = torch.cat([ans_vec, non_ans_vec], dim=0)
            X_list.append(feat.cpu().numpy().astype(np.float32))
            y_list.append(y_val)

    if not X_list:
        raise RuntimeError("No valid samples collected when building token dataset.")

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.float32)

    meta: Dict[str, Any] = {
        "scene": "social",
        "generator": "social_token_dataset_stream",
        "company": args.company,
        "thinking": bool(args.thinking),
        "zero": bool(args.zero),
        "limit": args.limit,
        "answer_mode": args.answer_mode,
        "feature_mode": args.feature_mode,
        "N": int(X.shape[0]),
        "D_feat": int(X.shape[1]),
    }

    ds = {
        "X": torch.from_numpy(X),
        "y": torch.from_numpy(y),
        "meta": meta,
    }
    import os

    os.makedirs(os.path.dirname(args.out_dataset_pt) or ".", exist_ok=True)
    torch.save(ds, args.out_dataset_pt)
    print(
        f"[Save] dataset.pt -> {args.out_dataset_pt} "
        f"(N={X.shape[0]}, D_feat={X.shape[1]}, answer_mode={args.answer_mode}, "
        f"feature_mode={args.feature_mode})"
    )


if __name__ == "__main__":
    main()

