#!/usr/bin/env python3
"""Score bare A/B next-token margins for the CETT P1 task gate."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM
from scripts.collect_decision_cett import load_jsonl, option_pair


def bare_token_id(llm: QwenChatLLM, option: str) -> int:
    ids = llm.tokenizer.encode(option, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"direct choice {option!r} is not one bare token: {ids}")
    return int(ids[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-dtype", default="bf16")
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.limit is not None:
        rows = rows[: args.limit]
    llm = QwenChatLLM(
        model_path=args.model,
        dtype=args.model_dtype,
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with args.out.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(rows):
            positive, negative, label_name = option_pair(record)
            logits = llm.next_token_logits(record["prompt"])
            positive_token = bare_token_id(llm, positive)
            negative_token = bare_token_id(llm, negative)
            margin = float((logits[positive_token] - logits[negative_token]).item())
            output = {
                "row": index,
                "state_id": record.get("state_id"),
                "task": record.get("task"),
                "task_version": record.get("task_version"),
                "condition": record.get("condition"),
                "split": record.get("split"),
                "template_family": record.get("template_family"),
                "positive_option_id": positive,
                "negative_option_id": negative,
                "positive_token_id": positive_token,
                "negative_token_id": negative_token,
                "label_name": label_name,
                "behavior_label": int(margin > 0),
                "logit_margin": margin,
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
            if index == 0 or (index + 1) % 20 == 0:
                rate = (index + 1) / max(time.time() - started, 1e-6)
                print(f"{index + 1}/{len(rows)} ({rate:.2f} rows/s)", flush=True)
    print(f"Wrote {args.out} n={len(rows)}")


if __name__ == "__main__":
    main()
