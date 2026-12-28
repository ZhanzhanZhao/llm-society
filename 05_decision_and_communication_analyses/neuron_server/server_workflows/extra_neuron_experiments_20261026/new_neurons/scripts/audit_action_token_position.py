#!/usr/bin/env python3
"""Audit direct-choice tokenization and the pre-choice decision position."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
NEURONS = Path("/root/neurons")
if str(NEURONS) not in sys.path:
    sys.path.insert(0, str(NEURONS))
import model_utils  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/workspace/data/models/Qwen3-8B")
    parser.add_argument("--out", type=Path, default=ROOT / "cett_v1" / "tokenizer_audit.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt = "Choose one option.\nOption A: first\nOption B: second\n\nAnswer:"
    messages = [{"role": "user", "content": prompt}]
    rendered = model_utils.apply_chat_template_no_thinking(
        tokenizer, messages, add_generation_prompt=True, tokenize=False
    )
    encoded = model_utils.apply_chat_template_no_thinking(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    variants = {}
    for option in ("A", "B"):
        option_variants = {}
        for text in (option, f" {option}", f"\n{option}"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            option_variants[repr(text)] = ids
        variants[option] = option_variants
    canonical = {
        option: tokenizer.encode(f" {option}", add_special_tokens=False) for option in ("A", "B")
    }
    template = tokenizer.chat_template or ""
    report = {
        "model": args.model,
        "token_A_id": canonical["A"][0] if len(canonical["A"]) == 1 else None,
        "token_B_id": canonical["B"][0] if len(canonical["B"]) == 1 else None,
        "single_token_A": len(canonical["A"]) == 1,
        "single_token_B": len(canonical["B"]) == 1,
        "all_variants": variants,
        "chat_template_hash": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "rendered_prompt_hash": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "prompt_token_count": int(encoded["input_ids"].shape[-1]),
        "decision_position_index": int(encoded["input_ids"].shape[-1] - 1),
        "decision_position_definition": "last prompt token whose hidden state produces first action-token logits",
        "action_token_in_model_input": False,
    }
    report["passed"] = bool(report["single_token_A"] and report["single_token_B"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
