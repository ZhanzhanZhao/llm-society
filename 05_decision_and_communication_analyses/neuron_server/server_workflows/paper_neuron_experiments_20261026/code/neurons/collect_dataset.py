# collect_data.py
from __future__ import annotations

import argparse
import json
import os
import random
import time
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import model_utils
import prompt_utils  # 你的 prompt_utils.py（包含 build_prompt_aligned / u_of_rho / collective_reward / apply_move）


# -----------------------------
# Helpers
# -----------------------------
def sha1_str(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    """
    鲁棒抽 JSON：抓第一段 {...}。
    """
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
    """规则：不能 move 到满员（occ[i] >= H）；stay 永远允许。"""
    if not (0 <= move_to < 9):
        return False
    if move_to == current_block:
        return True
    if occ[current_block] <= 0:
        return False
    if occ[move_to] >= H:
        return False
    return True


def multinomial_occ(total_pop: int, n_blocks: int = 9, rng: np.random.Generator | None = None) -> np.ndarray:
    """生成 sum(occ)=total_pop 的非负整数向量（Dirichlet + Multinomial）。"""
    rng = rng or np.random.default_rng()
    alpha = np.ones(n_blocks, dtype=np.float64)
    p = rng.dirichlet(alpha)
    occ = rng.multinomial(total_pop, p).astype(np.int64)
    return occ


def init_city_occ(
    H: int,
    total_pop: int,
    rng: np.random.Generator,
    init_var: float,
    n_blocks: int = 9,
    max_tries: int = 100,
    require_all_nonempty: bool = True,
) -> np.ndarray:
    """
    按人类实验 _init_city 逻辑生成街区占用向量。

    init_var 控制初始分布的不均衡程度（相对平均密度 rho0）：
      - init_var < 0：完全随机投放（balls-in-bins）
      - init_var = 0：完全均匀（各街区密度均为 rho0）
      - init_var > 0：在 rho0 附近按 N(rho0, (init_var*rho0)^2) 采样密度，再量化到整数
    """
    rho0 = total_pop / float(n_blocks * H)

    if init_var < 0:
        occ = np.zeros(n_blocks, dtype=np.int64)
        for _ in range(max_tries):
            occ = np.zeros(n_blocks, dtype=np.int64)
            idxs = rng.choice(n_blocks, total_pop, replace=True)
            for i in idxs:
                if occ[i] < H:
                    occ[i] += 1

            current_pop = int(occ.sum())
            while current_pop < total_pop:
                idx = int(rng.integers(0, n_blocks))
                if occ[idx] < H:
                    occ[idx] += 1
                    current_pop += 1

            if not require_all_nonempty or np.all(occ > 0):
                return occ
        return occ

    for _ in range(max_tries):
        if init_var <= 0:
            densities = np.ones(n_blocks, dtype=np.float64) * rho0
        else:
            std = init_var * rho0
            densities = rng.normal(rho0, std, size=n_blocks)
            densities = np.clip(densities, 0.0, 1.0)
            mean_density = float(np.mean(densities))
            if mean_density > 0:
                densities *= rho0 / mean_density
            densities = np.clip(densities, 0.0, 1.0)

        occ = np.round(densities * H).astype(np.int64)
        occ = np.clip(occ, 0, H)

        diff = total_pop - int(occ.sum())
        if diff != 0:
            idxs = rng.choice(n_blocks, abs(diff), replace=True)
            if diff > 0:
                for i in idxs:
                    if occ[i] < H:
                        occ[i] += 1
            else:
                for i in idxs:
                    if occ[i] > 0:
                        occ[i] -= 1

        if not require_all_nonempty or np.all(occ > 0):
            return occ

    return occ


def sample_setting(
    H: int,
    total_pop: int,
    rng: np.random.Generator,
    allow_overfull: bool = True,
    max_tries: int = 2000,
    init_var: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """
    生成 (occ, current_block):
    - sum(occ)=total_pop
    - occ[current_block] >= 1
    - allow_overfull=True: 允许出现 occ[i] >= H（制造“满员不可去”）
    - init_var: 若指定，则用 init_city_occ 生成 occ；None 时沿用 Dirichlet+Multinomial
    """
    for _ in range(max_tries):
        if init_var is not None:
            occ = init_city_occ(H, total_pop, rng, init_var=init_var)
        else:
            occ = multinomial_occ(total_pop, 9, rng=rng)
        nonzero = np.where(occ > 0)[0]
        if len(nonzero) == 0:
            continue
        current_block = int(rng.choice(nonzero))
        if not allow_overfull and np.any(occ >= H):
            continue
        return occ, current_block
    raise RuntimeError("Failed to sample a valid setting within max_tries.")


def count_existing_labels(jsonl_path: str) -> Tuple[int, int, int]:
    """
    断点续跑用：统计已有 pos/neg 条数。
    返回 (pos_count, neg_count, total_lines)
    """
    pos = neg = total = 0
    if not os.path.exists(jsonl_path):
        return 0, 0, 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
                if obj.get("label") == 1:
                    pos += 1
                elif obj.get("label") == 0:
                    neg += 1
            except Exception:
                continue
    return pos, neg, total


@dataclass
class SampleResult:
    ok: bool
    reason: str
    label: Optional[int]  # 1 positive, 0 negative, None for discard
    record: Optional[Dict[str, Any]]


# -----------------------------
# Core collector
# -----------------------------
class Collector:
    def __init__(
        self,
        model_path: str,
        device: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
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

        # 可选：让 matmul 更快一点（不影响结果语义）
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass

        # 打印设备信息，避免误判
        try:
            pdev = next(self.model.parameters()).device
            print(f"[Model] first_param_device={pdev}")
            if hasattr(self.model, "hf_device_map"):
                dm = getattr(self.model, "hf_device_map")
                if dm:
                    cpu_or_disk = any(v in ("cpu", "disk") for v in dm.values())
                    print(f"[Model] device_map=auto cpu_or_disk={cpu_or_disk}")
        except Exception:
            pass

    @torch.no_grad()
    def sample_n(self, prompt: str, n: int) -> List[str]:
        """
        用 num_return_sequences 一次生成 n 条。
        注意：这一步本身不能“中途早停”，早停发生在外层分批采样的 while 循环里。
        """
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
            use_cache=True,
        )

        prompt_len = inputs["input_ids"].shape[-1]
        texts = []
        for i in range(out.shape[0]):
            gen = out[i, prompt_len:]
            texts.append(self.tokenizer.decode(gen, skip_special_tokens=True).strip())
        return texts


def precompute_move_table(
    occ: np.ndarray, H: int, current_block: int
) -> Tuple[float, float, Dict[int, Tuple[float, float, bool]]]:
    """
    对 0..8 每个 move_to 预计算：
      dSelf, dCollective, satisfy=(dSelf<0 and dCollective>0)
    仅对合法 move 填表。
    """
    occ = np.asarray(occ, dtype=np.int64)
    base_total = prompt_utils.collective_reward(occ, H)
    base_self = float(prompt_utils.u_of_rho(np.array([occ[current_block] / float(H)], dtype=np.float64))[0])

    table: Dict[int, Tuple[float, float, bool]] = {}
    for mv in range(9):
        if not is_move_legal(occ, H, current_block, mv):
            continue
        occ2 = prompt_utils.apply_move(occ, current_block, mv)

        self_after = float(prompt_utils.u_of_rho(np.array([occ2[mv] / float(H)], dtype=np.float64))[0])
        dself = self_after - base_self

        total2 = prompt_utils.collective_reward(occ2, H)
        dcol = total2 - base_total

        sat = (dself < 0.0) and (dcol > 0.0)
        table[mv] = (float(dself), float(dcol), bool(sat))

    return float(base_total), float(base_self), table


def has_altruistic_option(
    occ: np.ndarray,
    H: int,
    current_block: int,
) -> bool:
    """是否存在合法落点使 dSelf < 0 且 dCollective > 0（altruistic sacrifice 选项）。"""
    _, _, move_table = precompute_move_table(occ, H, current_block)
    return any(sat for _, _, sat in move_table.values())


def classify_setting(
    collector: Collector,
    occ: np.ndarray,
    H: int,
    current_block: int,
    digits: int,
    allow_stay: bool,
    n_samples: int,
    step_samples: int,
    max_invalid: int,
    save_prompt: bool,
    save_samples: bool,
) -> SampleResult:
    """
    新早停策略：
    - 目标是拿到 n_samples 个“有效样本”（JSON可解析 + move 合法）
    - invalid 允许重试，超过 max_invalid 就判失败 parse_or_legal_failed
    - 一旦 sat=True 和 sat=False 混杂，立即 mixed_sign 早停
    - 拿满 n_samples 且不混：全 True => pos；全 False => neg
    """
    prompt = prompt_utils.build_prompt_aligned(
        occ=occ,
        H=H,
        current_block=current_block,
        digits=digits,
        allow_stay=allow_stay,
    )

    # setting_id 仅用于记录，不做去重
    setting_blob = {
        "occ": occ.tolist(),
        "H": int(H),
        "current_block": int(current_block),
        "digits": int(digits),
        "allow_stay": bool(allow_stay),
    }
    setting_id = sha1_str(json.dumps(setting_blob, sort_keys=True))

    base_total, base_self, move_table = precompute_move_table(occ, H, current_block)

    samples_text: List[str] = []
    samples_move: List[int] = []
    samples_dself: List[float] = []
    samples_dcol: List[float] = []
    samples_sat: List[bool] = []

    expected_sat: Optional[bool] = None
    invalid = 0

    # 直到收集到 n_samples 个有效样本
    while len(samples_sat) < n_samples:
        k = min(step_samples, n_samples - len(samples_sat))
        texts = collector.sample_n(prompt, k)

        if save_samples:
            samples_text.extend(texts)

        for t in texts:
            obj = extract_json_obj(t)
            if obj is None or "move_to_block" not in obj:
                invalid += 1
                if invalid > max_invalid:
                    return SampleResult(False, "parse_or_legal_failed", None, None)
                continue

            try:
                mv = int(obj["move_to_block"])
            except Exception:
                invalid += 1
                if invalid > max_invalid:
                    return SampleResult(False, "parse_or_legal_failed", None, None)
                continue

            if mv not in move_table:
                invalid += 1
                if invalid > max_invalid:
                    return SampleResult(False, "parse_or_legal_failed", None, None)
                continue

            dself, dcol, sat = move_table[mv]

            # 第一个有效样本决定“期望一致方向”
            if expected_sat is None:
                expected_sat = sat
            else:
                if sat != expected_sat:
                    return SampleResult(False, "mixed_sign", None, None)

            samples_move.append(mv)
            samples_dself.append(dself)
            samples_dcol.append(dcol)
            samples_sat.append(sat)

    # 拿满且不混：label 由 expected_sat 决定
    assert expected_sat is not None
    label = 1 if expected_sat else 0

    record: Dict[str, Any] = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setting_id": setting_id,
        "occ": occ.tolist(),
        "H": int(H),
        "current_block": int(current_block),
        "digits": int(digits),
        "allow_stay": bool(allow_stay),
        "base_total": float(base_total),
        "base_self": float(base_self),
        "invalid_count": int(invalid),
        "samples_move": samples_move,
        "samples_dSelf": samples_dself,
        "samples_dCollective": samples_dcol,
        "samples_satisfy": samples_sat,
        "label": int(label),
    }
    if save_prompt:
        record["prompt"] = prompt
    if save_samples:
        record["samples_text"] = samples_text

    return SampleResult(True, "accepted", label, record)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=model_utils.DEFAULT_MODEL_PATH)
    parser.add_argument("--out_dir", type=str, default="./data")
    parser.add_argument("--out_name", type=str, default="samples.jsonl")

    parser.add_argument("--H", type=int, default=20)
    parser.add_argument("--total_pop", type=int, default=-1, help="default = H*9/2")
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--allow_stay", action="store_true", default=True)
    parser.add_argument("--no_allow_stay", action="store_false", dest="allow_stay")

    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--step_samples", type=int, default=2, help="每次生成多少条，用于早停/重试（建议 2~4）")
    parser.add_argument("--max_invalid", type=int, default=6, help="每个 setting 最多允许多少次无效输出（解析失败/非法 move）")

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=60)

    parser.add_argument("--target_pos", type=int, default=200)
    parser.add_argument("--target_neg", type=int, default=200)
    parser.add_argument("--max_attempts", type=int, default=100000)

    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--allow_overfull", action="store_true", default=False)
    parser.add_argument("--no_allow_overfull", action="store_false", dest="allow_overfull")

    parser.add_argument("--save_prompt", action="store_true", default=False, help="jsonl 是否保存完整 prompt（会很大）")
    parser.add_argument("--save_samples", action="store_true", default=False, help="jsonl 是否保存每次采样原始文本（会很大）")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, args.out_name)

    H = args.H
    total_pop = args.total_pop if args.total_pop > 0 else int(H * 9 / 2)

    # 断点续跑：只统计已有 label 数量，不做去重
    pos_count, neg_count, total_lines = count_existing_labels(out_path)
    print(f"[Resume] existing lines={total_lines} pos={pos_count} neg={neg_count}")
    print(f"[Goal]   target: pos={args.target_pos}, neg={args.target_neg}")
    print(f"[Config] H={H}, total_pop={total_pop}, n_samples={args.n_samples}, step_samples={args.step_samples}, max_invalid={args.max_invalid}")

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[Warn] cuda requested but not available, fallback to cpu.")
        device = "cpu"

    collector = Collector(
        model_path=args.model_path,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    attempts = 0
    accepted = 0
    t0 = time.time()

    with open(out_path, "a", encoding="utf-8") as fout:
        while attempts < args.max_attempts and (pos_count < args.target_pos or neg_count < args.target_neg):
            attempts += 1

            try:
                occ, current_block = sample_setting(
                    H=H,
                    total_pop=total_pop,
                    rng=rng,
                    allow_overfull=args.allow_overfull,
                )
            except Exception as e:
                print("[Error] sampling setting failed:", e)
                continue

            res = classify_setting(
                collector=collector,
                occ=occ,
                H=H,
                current_block=current_block,
                digits=args.digits,
                allow_stay=args.allow_stay,
                n_samples=args.n_samples,
                step_samples=args.step_samples,
                max_invalid=args.max_invalid,
                save_prompt=args.save_prompt,
                save_samples=args.save_samples,
            )

            if not res.ok or res.record is None or res.label is None:
                if attempts % 50 == 0:
                    elapsed = time.time() - t0
                    print(f"[{attempts}] accepted={accepted} pos={pos_count} neg={neg_count} elapsed={elapsed:.1f}s (last={res.reason})")
                continue

            # 已够则不写
            if res.label == 1 and pos_count >= args.target_pos:
                continue
            if res.label == 0 and neg_count >= args.target_neg:
                continue

            fout.write(json.dumps(res.record, ensure_ascii=False) + "\n")
            fout.flush()

            accepted += 1
            if res.label == 1:
                pos_count += 1
            else:
                neg_count += 1

            if accepted % 10 == 0:
                elapsed = time.time() - t0
                print(f"[{attempts}] accepted={accepted} pos={pos_count}/{args.target_pos} neg={neg_count}/{args.target_neg} elapsed={elapsed:.1f}s")

    print("[Done]")
    print(f"attempts={attempts}, accepted={accepted}, pos={pos_count}, neg={neg_count}")
    print("saved to:", out_path)


if __name__ == "__main__":
    main()