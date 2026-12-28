#!/usr/bin/env python3
"""Compare raw and space-prefixed A/B token logits in an actual CETT prompt."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.input_jsonl.read_text(encoding="utf-8").splitlines()[0])
    llm = QwenChatLLM(
        model_path=args.model,
        dtype="bf16",
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    logits = llm.next_token_logits(record["prompt"])
    variants = {}
    for text in ("A", "B", " A", " B", "\nA", "\nB"):
        ids = llm.tokenizer.encode(text, add_special_tokens=False)
        variants[repr(text)] = {"ids": ids, "first_logit": float(logits[ids[0]])}
    generated = llm.generate(record["prompt"])
    report = {
        "prompt_ending": record["prompt"][-40:],
        "variants": variants,
        "greedy_generated": generated,
        "passed": len(variants[repr("A")]["ids"]) == 1 and len(variants[repr("B")]["ids"]) == 1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
