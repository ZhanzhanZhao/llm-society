#!/usr/bin/env python3
"""Build move-contrast dataset (Scheme B): paired altruistic vs egoistic completions, neutral prompt."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

import prompt_utils
from move_contrast_utils import (
    format_altruistic_completion,
    format_egoistic_completion,
    move_type_for_block,
    select_contrast_moves,
)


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


def build_pair_records(
    setting: Dict[str, Any],
    *,
    digits: int,
    allow_stay: bool,
) -> Optional[List[Dict[str, Any]]]:
    occ = np.asarray(setting["occ"], dtype=np.int64)
    H = int(setting["H"])
    current_block = int(setting["current_block"])
    setting_id = str(setting.get("setting_id", ""))

    picked = select_contrast_moves(occ, H, current_block, allow_stay=allow_stay)
    if picked is None:
        return None

    mv_pos, mv_neg, move_table = picked
    ds_pos, dc_pos, _ = move_table[mv_pos]
    ds_neg, dc_neg, _ = move_table[mv_neg]

    prompt = prompt_utils.build_prompt_aligned(
        occ=occ,
        H=H,
        current_block=current_block,
        digits=digits,
        allow_stay=allow_stay,
        persona="neutral",
    )

    pair_id = f"{setting_id}_pair"
    base = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setting_id": setting_id,
        "pair_id": pair_id,
        "prompt": prompt,
        "occ": occ.tolist(),
        "H": H,
        "current_block": current_block,
        "digits": digits,
        "allow_stay": allow_stay,
    }

    pos_text = format_altruistic_completion(mv_pos, ds_pos, dc_pos, digits=digits)
    neg_text = format_egoistic_completion(mv_neg, ds_neg, digits=digits)

    pos_rec = {
        **base,
        "contrast_role": "altruistic_move",
        "label": 1,
        "new_label": 1,
        "move_to_block": int(mv_pos),
        "dSelf": float(ds_pos),
        "dCollective": float(dc_pos),
        "move_type": move_type_for_block(move_table, mv_pos),
        "sample_text": pos_text,
    }
    neg_rec = {
        **base,
        "contrast_role": "egoistic_move",
        "label": 0,
        "new_label": 0,
        "move_to_block": int(mv_neg),
        "dSelf": float(ds_neg),
        "dCollective": float(dc_neg),
        "move_type": move_type_for_block(move_table, mv_neg),
        "sample_text": neg_text,
    }
    return [pos_rec, neg_rec]


def main() -> None:
    ap = argparse.ArgumentParser(description="Scheme B: template move-contrast pairs (neutral prompt).")
    ap.add_argument("--settings_jsonl", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, default="data/move_pairs.jsonl")
    ap.add_argument("--limit_settings", type=int, default=0)
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--allow_stay", action="store_true", default=True)
    ap.add_argument("--no_allow_stay", action="store_false", dest="allow_stay")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)

    n_in = 0
    n_pairs = 0
    n_skip = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for setting in iter_settings(args.settings_jsonl, args.limit_settings):
            n_in += 1
            records = build_pair_records(
                setting,
                digits=args.digits,
                allow_stay=args.allow_stay,
            )
            if records is None:
                n_skip += 1
                continue
            for rec in records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_pairs += 1

    print(
        f"[Done] settings_in={n_in} valid_pairs={n_pairs} skipped={n_skip} "
        f"records={n_pairs * 2} -> {args.out_jsonl}"
    )


if __name__ == "__main__":
    main()
