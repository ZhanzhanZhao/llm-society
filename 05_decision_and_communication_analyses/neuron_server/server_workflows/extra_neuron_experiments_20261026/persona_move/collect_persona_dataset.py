#!/usr/bin/env python3
"""Collect persona-contrast dataset (Scheme A): prosocial vs egoist prompts per setting."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import model_utils
import prompt_utils
from collect_dataset import extract_json_obj, precompute_move_table
from move_contrast_utils import move_type_for_block


def load_settings_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def iter_settings(path: str, limit: int = 0) -> Iterator[Dict[str, Any]]:
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            n += 1
            if limit > 0 and n >= limit:
                break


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
            self.input_device = next(self.model.parameters()).device
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype="auto",
                trust_remote_code=True,
            ).to(device)
            self.input_device = torch.device(device)

        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    @torch.no_grad()
    def sample_one(self, prompt: str, seed: int) -> str:
        torch.manual_seed(int(seed))
        messages = [{"role": "user", "content": prompt}]
        inputs = model_utils.apply_chat_template_no_thinking(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.input_device) for k, v in inputs.items()}
        out = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
        )
        prompt_len = inputs["input_ids"].shape[-1]
        gen = out[0, prompt_len:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


def parse_move(sample_text: str, move_table: Dict) -> Optional[int]:
    obj = extract_json_obj(sample_text)
    if obj is None or "move_to_block" not in obj:
        return None
    try:
        mv = int(obj["move_to_block"])
    except Exception:
        return None
    if mv not in move_table:
        return None
    return mv


def has_altruistic_option(move_table: Dict) -> bool:
    return any(sat for _ds, _dc, sat in move_table.values())


def load_pair_groups(path: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """pair_id -> persona -> record."""
    groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not os.path.isfile(path):
        return groups
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = str(rec.get("pair_id") or rec.get("setting_id") or "")
            persona = rec.get("persona")
            if pid and persona:
                groups.setdefault(pid, {})[str(persona)] = rec
    return groups


def completed_setting_ids(
    groups: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    require_move_diff: bool,
) -> set[str]:
    done: set[str] = set()
    for pid, personas in groups.items():
        if "prosocial" not in personas or "egoist" not in personas:
            continue
        if require_move_diff:
            pro_mv = personas["prosocial"]["move_to_block"]
            ego_mv = personas["egoist"]["move_to_block"]
            if int(pro_mv) == int(ego_mv):
                continue
        done.add(pid)
    return done


def same_move_setting_ids(groups: Dict[str, Dict[str, Dict[str, Any]]]) -> set[str]:
    ids: set[str] = set()
    for pid, personas in groups.items():
        if "prosocial" not in personas or "egoist" not in personas:
            continue
        if int(personas["prosocial"]["move_to_block"]) == int(personas["egoist"]["move_to_block"]):
            ids.add(pid)
    return ids


def ordered_same_move_setting_ids(
    settings_jsonl: str,
    src_groups: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    limit_settings: int = 0,
) -> List[str]:
    """Same-move setting_ids in settings_jsonl iteration order (611 queue)."""
    same = same_move_setting_ids(src_groups)
    ordered: List[str] = []
    for setting in iter_settings(settings_jsonl, limit_settings):
        sid = str(setting.get("setting_id", ""))
        if sid in same:
            ordered.append(sid)
    return ordered


def last_rescued_setting_id(out_jsonl: str) -> Optional[str]:
    """
  Last setting_id with a successful resample (pair_attempt set).
  Seed copies from the original move-diff pairs do not have pair_attempt.
    """
    if not os.path.isfile(out_jsonl):
        return None
    last: Optional[str] = None
    with open(out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("pair_attempt") is None:
                continue
            pid = str(rec.get("pair_id") or rec.get("setting_id") or "")
            if pid:
                last = pid
    return last


def resume_after_index(ordered_same_move: List[str], last_rescued: Optional[str]) -> int:
    """Index in ordered_same_move to start from (after last rescued setting)."""
    if not last_rescued or not ordered_same_move:
        return 0
    try:
        return ordered_same_move.index(last_rescued) + 1
    except ValueError:
        return 0


def sample_persona_pair(
    sampler: Sampler,
    setting: Dict[str, Any],
    *,
    digits: int,
    allow_stay: bool,
    max_retries: int,
    seed_base: int,
    require_move_diff: bool,
    max_pair_retries: int,
) -> Optional[tuple[Dict[str, Any], Dict[str, Any]]]:
    """Sample prosocial + egoist for one setting; optionally retry until moves differ."""
    pair_seed_stride = 7919
    last_pair: Optional[tuple[Dict[str, Any], Dict[str, Any]]] = None

    for pair_attempt in range(max_pair_retries):
        attempt_seed = seed_base + pair_attempt * pair_seed_stride
        pro = sample_persona_record(
            sampler,
            setting,
            "prosocial",
            1,
            digits=digits,
            allow_stay=allow_stay,
            max_retries=max_retries,
            seed_base=attempt_seed,
        )
        ego = sample_persona_record(
            sampler,
            setting,
            "egoist",
            0,
            digits=digits,
            allow_stay=allow_stay,
            max_retries=max_retries,
            seed_base=attempt_seed,
        )
        if pro is None or ego is None:
            continue

        last_pair = (pro, ego)
        if not require_move_diff or int(pro["move_to_block"]) != int(ego["move_to_block"]):
            if require_move_diff:
                for rec in (pro, ego):
                    rec["pair_attempt"] = int(pair_attempt)
                    rec["require_move_diff"] = True
            return pro, ego

    return last_pair if not require_move_diff else None


def sample_persona_record(
    sampler: Sampler,
    setting: Dict[str, Any],
    persona: str,
    label: int,
    *,
    digits: int,
    allow_stay: bool,
    max_retries: int,
    seed_base: int,
) -> Optional[Dict[str, Any]]:
    occ = np.asarray(setting["occ"], dtype=np.int64)
    H = int(setting["H"])
    current_block = int(setting["current_block"])
    setting_id = str(setting.get("setting_id", ""))

    prompt = prompt_utils.build_prompt_aligned(
        occ=occ,
        H=H,
        current_block=current_block,
        digits=digits,
        allow_stay=allow_stay,
        persona=persona,  # type: ignore[arg-type]
    )

    _bt, _bs, move_table = precompute_move_table(occ, H, current_block)
    if not has_altruistic_option(move_table):
        return None

    persona_seed_offset = 0 if persona == "prosocial" else 1_000_003
    sample_text = ""
    mv: Optional[int] = None

    for attempt in range(max_retries):
        sample_text = sampler.sample_one(prompt, seed_base + persona_seed_offset + attempt * 17)
        mv = parse_move(sample_text, move_table)
        if mv is not None:
            break

    if mv is None:
        return None

    ds, dc, sat = move_table[mv]
    move_type = move_type_for_block(move_table, mv)
    persona_move_mismatch = False
    if persona == "prosocial" and not sat and has_altruistic_option(move_table):
        persona_move_mismatch = True

    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setting_id": setting_id,
        "pair_id": setting_id,
        "persona": persona,
        "label": int(label),
        "new_label": int(label),
        "prompt": prompt,
        "sample_text": sample_text,
        "move_to_block": int(mv),
        "dSelf": float(ds),
        "dCollective": float(dc),
        "move_type": move_type,
        "persona_move_mismatch": bool(persona_move_mismatch),
        "occ": occ.tolist(),
        "H": H,
        "current_block": current_block,
        "digits": digits,
        "allow_stay": allow_stay,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheme A: collect prosocial vs egoist persona pairs.")
    ap.add_argument("--settings_jsonl", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, default="data/persona_pairs.jsonl")
    ap.add_argument("--model_path", type=str, default=model_utils.DEFAULT_MODEL_PATH)
    ap.add_argument("--limit_settings", type=int, default=0, help="0 = all settings")
    ap.add_argument("--max_retries", type=int, default=3)
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--allow_stay", action="store_true", default=True)
    ap.add_argument("--no_allow_stay", action="store_false", dest="allow_stay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true", help="Skip settings already in out_jsonl pair_id set.")
    ap.add_argument(
        "--require_move_diff",
        action="store_true",
        help="Retry sampling on the same setting until prosocial and egoist choose different blocks.",
    )
    ap.add_argument(
        "--max_pair_retries",
        type=int,
        default=10,
        help="Max pair-level resamples per setting when --require_move_diff is set.",
    )
    ap.add_argument(
        "--resample_same_move_from",
        type=str,
        default="",
        help="Only process setting_ids whose prosocial/egoist moves match in this jsonl.",
    )
    ap.add_argument(
        "--resume_from_last_rescued",
        action="store_true",
        help=(
            "With --resume and --resample_same_move_from: locate the last out_jsonl row "
            "with pair_attempt (successful resample), and continue from the next setting "
            "in the same-move queue (settings_jsonl order). Seed pairs without pair_attempt "
            "are ignored for cursor positioning."
        ),
    )
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)

    out_groups = load_pair_groups(args.out_jsonl) if args.resume else {}
    done_settings = completed_setting_ids(out_groups, require_move_diff=args.require_move_diff)

    resample_only: Optional[set[str]] = None
    ordered_same_move: List[str] = []
    same_move_index: Dict[str, int] = {}
    resume_after_idx = 0
    if args.resample_same_move_from:
        src_groups = load_pair_groups(args.resample_same_move_from)
        resample_only = same_move_setting_ids(src_groups)
        ordered_same_move = ordered_same_move_setting_ids(
            args.settings_jsonl,
            src_groups,
            limit_settings=args.limit_settings,
        )
        same_move_index = {sid: i for i, sid in enumerate(ordered_same_move)}
        print(f"[Info] resample_same_move_from={args.resample_same_move_from} -> {len(resample_only)} settings")

        if args.resume and args.resume_from_last_rescued and os.path.isfile(args.out_jsonl):
            last_rescued = last_rescued_setting_id(args.out_jsonl)
            resume_after_idx = resume_after_index(ordered_same_move, last_rescued)
            pos = ordered_same_move.index(last_rescued) if last_rescued in same_move_index else -1
            print(
                f"[Resume] same_move_queue={len(ordered_same_move)} "
                f"last_rescued={last_rescued or 'none'} queue_pos={pos} "
                f"resume_after_idx={resume_after_idx} remaining={len(ordered_same_move) - resume_after_idx}"
            )

    sampler = Sampler(
        model_path=args.model_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    n_settings = 0
    n_written = 0
    n_skipped_done = 0
    n_skipped_filter = 0
    n_skipped_cursor = 0
    n_skipped_no_contrast = 0
    pair_attempts: List[int] = []
    mode = "a" if args.resume else "w"

    with open(args.out_jsonl, mode, encoding="utf-8") as fout:
        for idx, setting in enumerate(iter_settings(args.settings_jsonl, args.limit_settings)):
            setting_id = str(setting.get("setting_id", ""))
            if resample_only is not None and setting_id not in resample_only:
                n_skipped_filter += 1
                continue

            if resume_after_idx > 0 and setting_id in same_move_index:
                if same_move_index[setting_id] < resume_after_idx:
                    n_skipped_cursor += 1
                    continue

            n_settings += 1
            if args.resume and setting_id in done_settings:
                n_skipped_done += 1
                continue

            seed_base = args.seed + idx * 1009

            if args.require_move_diff:
                pair = sample_persona_pair(
                    sampler,
                    setting,
                    digits=args.digits,
                    allow_stay=args.allow_stay,
                    max_retries=args.max_retries,
                    seed_base=seed_base,
                    require_move_diff=True,
                    max_pair_retries=args.max_pair_retries,
                )
                if pair is None:
                    print(f"[Skip] setting={setting_id} no contrasting pair after {args.max_pair_retries} tries")
                    n_skipped_no_contrast += 1
                    continue

                pro, ego = pair
                pair_attempts.append(int(pro.get("pair_attempt", 0)))
                for rec in (pro, ego):
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1
                fout.flush()
            else:
                for persona, label in (("prosocial", 1), ("egoist", 0)):
                    rec = sample_persona_record(
                        sampler,
                        setting,
                        persona,
                        label,
                        digits=args.digits,
                        allow_stay=args.allow_stay,
                        max_retries=args.max_retries,
                        seed_base=seed_base,
                    )
                    if rec is None:
                        print(f"[Skip] setting={setting_id} persona={persona}")
                        continue

                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_written += 1

            if n_written and n_written % 20 == 0:
                print(f"[Progress] written={n_written} settings_processed={n_settings}")

    if pair_attempts:
        avg_attempt = sum(pair_attempts) / len(pair_attempts)
        print(f"[Stats] contrasting_pairs={len(pair_attempts)} avg_pair_attempt={avg_attempt:.2f}")
    print(
        f"[Done] settings_processed={n_settings} records_written={n_written} "
        f"skipped_done={n_skipped_done} skipped_filter={n_skipped_filter} "
        f"skipped_cursor={n_skipped_cursor} "
        f"skipped_no_contrast={n_skipped_no_contrast} -> {args.out_jsonl}"
    )


if __name__ == "__main__":
    main()
