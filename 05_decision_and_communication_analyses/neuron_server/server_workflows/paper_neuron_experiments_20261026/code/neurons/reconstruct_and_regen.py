from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import model_utils
import prompt_utils


# -----------------------------
# JSON / legality
# -----------------------------
def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    s = text.find("{")
    e = text.rfind("}")
    if s == -1 or e == -1 or e <= s:
        return None
    snippet = text[s : e + 1].strip()
    try:
        return json.loads(snippet)
    except Exception:
        return None


def is_move_legal(occ: np.ndarray, H: int, current_block: int, move_to: int) -> bool:
    if not (0 <= move_to < 9):
        return False
    if move_to == current_block:
        return True
    if occ[current_block] <= 0:
        return False
    if occ[move_to] >= H:
        return False
    return True


def precompute_move_table(
    occ: np.ndarray, H: int, current_block: int, allow_stay: bool = True
) -> Dict[int, Tuple[float, float, bool]]:
    """
    table[mv] = (dSelf, dCollective, sat)
    sat := (dSelf < 0 and dCollective > 0)
    仅对合法 move 填表；stay 由 is_move_legal 保证合法
    """
    occ = np.asarray(occ, dtype=np.int64)

    base_total = prompt_utils.collective_reward(occ, H)
    base_self = float(prompt_utils.u_of_rho(np.array([occ[current_block] / float(H)], dtype=np.float64))[0])

    table: Dict[int, Tuple[float, float, bool]] = {}
    for mv in range(9):
        if not allow_stay and mv == current_block:
            continue
        if not is_move_legal(occ, H, current_block, mv):
            continue

        occ2 = prompt_utils.apply_move(occ, current_block, mv)

        self_after = float(prompt_utils.u_of_rho(np.array([occ2[mv] / float(H)], dtype=np.float64))[0])
        dself = self_after - base_self

        total2 = prompt_utils.collective_reward(occ2, H)
        dcol = total2 - base_total

        sat = (dself < 0.0) and (dcol > 0.0)
        table[mv] = (float(dself), float(dcol), bool(sat))

    return table


# -----------------------------
# Model wrapper
# -----------------------------
class Sampler:
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 80,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ):
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if device == "auto":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype="auto",
                trust_remote_code=True,
            ).to(device)

        self.model.eval()

        try:
            print("[Model] first_param_device:", next(self.model.parameters()).device)
        except Exception:
            pass

    @torch.no_grad()
    def sample_batch(self, prompt: str, n: int) -> List[str]:
        messages = [{"role": "user", "content": prompt}]
        inputs = model_utils.apply_chat_template_no_thinking(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        if self.device == "auto":
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
        else:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        out = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        prompt_len = inputs["input_ids"].shape[-1]
        texts = []
        for i in range(out.shape[0]):
            gen = out[i, prompt_len:]
            texts.append(self.tokenizer.decode(gen, skip_special_tokens=True).strip())
        return texts


# -----------------------------
# Regenerate per record
# -----------------------------
def regen_until_label_match(
    sampler: Sampler,
    rec: Dict[str, Any],
    batch_size: int,
    max_batches: int,
) -> Dict[str, Any]:
    """
    对单条旧记录 rec：
    - 重建 prompt
    - 采样若干批，每批 batch_size 条
    - 找到第一条 sat 与旧 label 一致的样本
    返回一个新记录（包含 prompt + chosen sample + new_label 等）
    """
    occ = np.array(rec["occ"], dtype=np.int64)
    H = int(rec["H"])
    current_block = int(rec["current_block"])
    digits = int(rec.get("digits", 3))
    allow_stay = bool(rec.get("allow_stay", True))

    old_label = int(rec["label"])  # 1/0
    want_sat = (old_label == 1)

    prompt = prompt_utils.build_prompt_aligned(
        occ=occ, H=H, current_block=current_block, digits=digits, allow_stay=allow_stay
    )

    move_table = precompute_move_table(occ, H, current_block, allow_stay=allow_stay)

    invalid = 0
    tried = 0

    for b in range(max_batches):
        texts = sampler.sample_batch(prompt, batch_size)
        for t in texts:
            tried += 1
            obj = extract_json_obj(t)
            if obj is None or "move_to_block" not in obj:
                invalid += 1
                continue
            try:
                mv = int(obj["move_to_block"])
            except Exception:
                invalid += 1
                continue
            if mv not in move_table:
                invalid += 1
                continue

            dself, dcol, sat = move_table[mv]
            if sat == want_sat:
                # 接受：label 一致即可
                new_rec = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "setting_id": rec.get("setting_id", None),
                    "occ": rec["occ"],
                    "H": H,
                    "current_block": current_block,
                    "digits": digits,
                    "allow_stay": allow_stay,
                    "old_label": old_label,
                    "new_label": int(sat),
                    "chosen_move": mv,
                    "chosen_dSelf": dself,
                    "chosen_dCollective": dcol,
                    "invalid_count": invalid,
                    "tried_samples": tried,
                    "prompt": prompt,
                    "sample_text": t,
                }
                return new_rec

    raise RuntimeError(
        f"Failed to match label after {max_batches} batches (tried={tried}, invalid={invalid})."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", type=str, required=True, help="旧数据 jsonl 路径")
    ap.add_argument("--out_jsonl", type=str, required=True, help="输出 jsonl 路径（追加写）")

    ap.add_argument("--model_path", type=str, default=model_utils.DEFAULT_MODEL_PATH)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=80)

    ap.add_argument("--batch_size", type=int, default=8, help="每批采样多少条")
    ap.add_argument("--max_batches", type=int, default=50, help="最多采样多少批")
    ap.add_argument("--limit", type=int, default=-1, help="只处理前 N 条，-1=全部")

    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)

    sampler = Sampler(
        model_path=args.model_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    n_in = 0
    n_ok = 0
    n_fail = 0

    with open(args.in_jsonl, "r", encoding="utf-8") as fin, open(args.out_jsonl, "a", encoding="utf-8") as fout:
        for line in fin:
            if args.limit > 0 and n_in >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            n_in += 1
            rec = json.loads(line)

            try:
                new_rec = regen_until_label_match(
                    sampler=sampler,
                    rec=rec,
                    batch_size=args.batch_size,
                    max_batches=args.max_batches,
                )
                fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += 1
            except Exception as e:
                n_fail += 1
                # 也把失败记录下来，方便排查
                fail_rec = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "setting_id": rec.get("setting_id", None),
                    "occ": rec.get("occ"),
                    "H": rec.get("H"),
                    "current_block": rec.get("current_block"),
                    "old_label": rec.get("label"),
                    "error": str(e),
                }
                fout.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
                fout.flush()

            if n_in % 20 == 0:
                print(f"[{n_in}] ok={n_ok} fail={n_fail}")

    print("[Done] in=", n_in, "ok=", n_ok, "fail=", n_fail)


if __name__ == "__main__":
    main()