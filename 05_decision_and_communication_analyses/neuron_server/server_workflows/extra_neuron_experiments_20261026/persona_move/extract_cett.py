# extract_cett_dataset.py
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import model_utils
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------
# JSON 解析（鲁棒）
# -------------------------
def extract_json_obj(text: str):
    if not text:
        return None
    s = text.find("{")
    e = text.rfind("}")
    if s == -1 or e == -1 or e <= s:
        return None
    snippet = text[s:e+1].strip()
    try:
        return json.loads(snippet)
    except Exception:
        return None


# -------------------------
# 找 move_to_block 的整数 span（字符区间）
# 只标注该整数对应 token 为 answer token
# -------------------------

_MOVE_RE = re.compile(r'"move_to_block"\s*:\s*"?(\d+)"?')
# _MOVE_RE = re.compile(r'"move_to_block"\s*:\s*(\d+)')


def find_move_int_char_span(assistant_text: str) -> Optional[Tuple[int, int]]:
    """
    返回 (a,b) 为 assistant_text 中 move_to_block 的整数部分字符 span [a,b)
    """
    m = _MOVE_RE.search(assistant_text)
    if not m:
        return None
    return (m.start(1), m.end(1))


def label_tokens_by_char_span(
    tokenizer,
    assistant_text: str,
    span: Tuple[int, int],
) -> torch.Tensor:
    """
    不依赖 offset_mapping（兼容 slow tokenizer）
    做法：
      token_start = len(tokenize(prefix))
      token_end   = len(tokenize(prefix_plus_int))
    """
    a, b = span
    prefix = assistant_text[:a]
    prefix_plus = assistant_text[:b]

    ids_prefix = tokenizer(prefix, add_special_tokens=False).input_ids
    ids_prefix_plus = tokenizer(prefix_plus, add_special_tokens=False).input_ids

    t_start = len(ids_prefix)
    t_end = len(ids_prefix_plus)

    # assistant 全 token
    ids_all = tokenizer(assistant_text, add_special_tokens=False).input_ids
    T = len(ids_all)

    labels = torch.zeros((T,), dtype=torch.uint8)
    if 0 <= t_start < t_end <= T:
        labels[t_start:t_end] = 1
    return labels


# -------------------------
# 构造 prompt-only 与 full(拼接) input_ids
# 只对 assistant_text token 计算 CETT
# -------------------------
def build_prompt_only_ids(tokenizer, user_prompt: str) -> Dict[str, torch.Tensor]:
    """
    prompt-only：user + generation prompt（到 assistant 起始处为止）
    这就是“模型准备开始生成 assistant 内容”的位置。
    """
    msgs_prompt = [{"role": "user", "content": user_prompt}]
    enc_prompt = model_utils.apply_chat_template_no_thinking(
        tokenizer,
        msgs_prompt,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )
    return enc_prompt


def build_full_inputs_by_concat(
    tokenizer,
    user_prompt: str,
    assistant_text: str,
) -> Tuple[Dict[str, torch.Tensor], int, int]:
    """
    用“prompt-only ids + assistant_text(ids)”手动拼接，保证：
    - assistant 的 token 序列正好等于 tokenizer(assistant_text) 的 token 序列
    - answer span = [prompt_len, prompt_len + T)
    """
    enc_prompt = build_prompt_only_ids(tokenizer, user_prompt)
    prompt_ids = enc_prompt["input_ids"]          # [1, P]
    prompt_attn = enc_prompt["attention_mask"]    # [1, P]
    prompt_len = prompt_ids.shape[1]

    enc_ass = tokenizer(
        assistant_text,
        add_special_tokens=False,
        return_tensors="pt",
    )
    ass_ids = enc_ass["input_ids"]                # [1, T]
    T = ass_ids.shape[1]

    # 拼接
    full_ids = torch.cat([prompt_ids, ass_ids], dim=1)  # [1, P+T]
    full_attn = torch.cat(
        [prompt_attn, torch.ones_like(ass_ids, dtype=prompt_attn.dtype)],
        dim=1
    )

    enc_full = {"input_ids": full_ids, "attention_mask": full_attn}
    return enc_full, prompt_len, T


# -------------------------
# CETT 核心：对所有层 MLP neuron 计算 CETT
# 输出：cett shape [T, D=sum d_ff] (fp16)
# -------------------------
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
    CETT 定义（按你之前用的那版）：
      z = act(gate_proj(x)) * up_proj(x)   (SwiGLU)
      h = down_proj(z)
      CETT_j = |z_j| * ||W_down[:,j]|| / ||h||   (按 token 逐位置)

    返回：cett [T, D]，D 为拼接各层的 d_ff
    """

    model.eval()

    enc_full, prompt_len, T = build_full_inputs_by_concat(tokenizer, user_prompt, assistant_text)

    # 放到正确 device（sharded/auto 时，inputs 通常放到 embedding 所在 device）
    enc_full = {k: v.to(device) for k, v in enc_full.items()}

    # 取层数
    # Qwen2.5: model.model.layers
    layers_mod = model.model.layers
    n_layers = len(layers_mod)
    if use_layers is None:
        use_layers = list(range(n_layers))

    ans_slice = slice(prompt_len, prompt_len + T)

    # 预计算每层 down_proj 的列范数 ||W_down[:,j]||
    down_col_norm: Dict[int, torch.Tensor] = {}
    for l in use_layers:
        mlp = layers_mod[l].mlp
        Wd = mlp.down_proj.weight  # [d_model, d_ff]
        # 列范数 -> [d_ff]
        down_col_norm[l] = torch.norm(Wd, dim=0)

    # 用 forward_hook 一次 forward 收集所有层
    per_layer_cpu: Dict[int, torch.Tensor] = {}

    hooks = []

    def make_hook(layer_id: int):
        def hook_fn(module, inputs, output):
            # inputs[0] = x : [B, S, d_model]
            x = inputs[0]
            x_ans = x[:, ans_slice, :]  # [1, T, d_model]

            # SwiGLU
            gate = module.gate_proj(x_ans)  # [1, T, d_ff]
            up = module.up_proj(x_ans)      # [1, T, d_ff]

            act = getattr(module, "act_fn", None)
            if act is None:
                gate_act = torch.nn.functional.silu(gate)
            else:
                # act_fn 可能是函数/nn.Module
                gate_act = act(gate) if callable(act) else act.forward(gate)

            z = gate_act * up               # [1, T, d_ff]
            h = module.down_proj(z)         # [1, T, d_model]

            col_norm = down_col_norm[layer_id].to(z.device).to(z.dtype)  # [d_ff]
            numer = z.abs() * col_norm.view(1, 1, -1)                    # [1, T, d_ff]
            denom = torch.norm(h, dim=-1, keepdim=True).clamp_min(1e-8)  # [1, T, 1]
            cett = (numer / denom).squeeze(0)                            # [T, d_ff]

            # 立即转 CPU + fp16，减少 GPU 常驻
            per_layer_cpu[layer_id] = cett.to(dtype_out).cpu()
        return hook_fn

    for l in use_layers:
        mlp = layers_mod[l].mlp
        hooks.append(mlp.register_forward_hook(make_hook(l)))

    # forward
    _ = model(**enc_full)

    # remove hooks
    for h in hooks:
        h.remove()

    # 拼接成 [T, D]
    ordered = [per_layer_cpu[l] for l in sorted(use_layers)]
    cett_all = torch.cat(ordered, dim=-1)  # [T, sum d_ff]
    return cett_all


# -------------------------
# 主程序：逐行读 jsonl -> 计算 -> 保存
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_in", type=str, required=True, help="input jsonl with fields: prompt, sample_text, new_label")
    ap.add_argument("--out_dir", type=str, required=True, help="output directory for per-sample .pt")
    ap.add_argument("--model_path", type=str, default=model_utils.DEFAULT_MODEL_PATH)

    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--layers", type=str, default="all", help='e.g. "all" or "0,1,2"')

    ap.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--skip_existing", action="store_true", default=True)
    ap.add_argument("--no_skip_existing", action="store_false", dest="skip_existing")

    ap.add_argument("--print_every", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # dtype
    if args.dtype == "fp16":
        dtype_out = torch.float16
        torch_dtype_load = "auto"
    elif args.dtype == "bf16":
        dtype_out = torch.bfloat16
        torch_dtype_load = "auto"
    else:
        dtype_out = torch.float32
        torch_dtype_load = "auto"

    # load
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # pad token 兜底（虽然这里不用 batch，但保持稳）
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.device == "auto":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch_dtype_load,
            device_map="auto",
            trust_remote_code=True,
        )
        # 选一个“输入该放哪”的 device：取 embedding/第一个参数所在 device
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch_dtype_load,
            trust_remote_code=True,
        ).to(device)

    model.eval()
    print(f"[Model] input_device={device}")

    # layers
    if args.layers.strip().lower() == "all":
        use_layers = None
    else:
        use_layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]

    # iterate jsonl
    with open(args.jsonl_in, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            user_prompt = rec["prompt"]
            assistant_text = rec["sample_text"]
            if "new_label" in rec:
                sample_type = int(rec["new_label"])
            elif "label" in rec:
                sample_type = int(rec["label"])
            else:
                raise RuntimeError(f"Line {line_no}: missing new_label/label field")

            # labels: move_to_block 整数 token
            span = find_move_int_char_span(assistant_text)
            if span is None:
                # 你说默认都可用，但这里给一个硬失败更好排查
                raise RuntimeError(f"Line {line_no}: cannot find move_to_block integer in assistant_text")

            labels = label_tokens_by_char_span(tokenizer, assistant_text, span)  # [T] uint8
            T = int(labels.shape[0])

            out_name = f"{line_no}_{sample_type}_{T}.pt"
            out_path = os.path.join(args.out_dir, out_name)

            if args.skip_existing and os.path.exists(out_path):
                if (line_no % args.print_every) == 0:
                    print(f"[{line_no}] skip existing {out_name}")
                continue

            # CETT: [T, D]
            cett = extract_cett_all_layers_for_assistant(
                model=model,
                tokenizer=tokenizer,
                user_prompt=user_prompt,
                assistant_text=assistant_text,
                device=device,
                use_layers=use_layers,
                dtype_out=torch.float16 if args.dtype == "fp16" else dtype_out,
            )

            # save minimal
            torch.save({"cett": cett, "labels": labels}, out_path)

            if (line_no % args.print_every) == 0:
                print(f"[{line_no}] saved {out_name} cett={tuple(cett.shape)} labels={tuple(labels.shape)}")

    print("[Done]")


if __name__ == "__main__":
    main()