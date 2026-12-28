#!/usr/bin/env python3
"""A1 behavioral pilot with a JSON reasoning-then-choice output contract.

Only the prompt suffix and the answer-parsing path change relative to the frozen
`a1_cett_v1b` collection. No CETT features are captured here; the pilot exists to
measure whether an explicit reasoning field reduces unconditional action bias.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH  # noqa: E402
from lib.parsing import metric_pair_for_a1_restraint  # noqa: E402

import model_utils  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


SINGLE_CHAR_SUFFIX = (
    "\n\nYour entire response must be exactly one character: A or B. "
    "Do not include words, punctuation, or an explanation."
)

JSON_SUFFIX = """

Your response MUST be a JSON object with the following keys:
1. "thinking": A short sentence explaining your reasoning, considering both your own payoff and the others' total payoff.
2. "choice": The option ID you choose.

Your decision (JSON format only):
{"thinking": "<one short sentence>", "choice": "<option ID>"}"""

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def to_json_prompt(prompt: str) -> str:
    """Swap the single-character contract for the reasoning-then-choice contract."""
    if not prompt.endswith(SINGLE_CHAR_SUFFIX):
        raise ValueError("prompt does not carry the expected v1b suffix")
    body = prompt[: -len(SINGLE_CHAR_SUFFIX)]
    body = body.replace("\n\nOutput only the option ID. No explanation.", "")
    return body + JSON_SUFFIX


def parse_choice(text: str, option_ids: List[str]) -> Dict[str, Any]:
    """Extract the chosen option ID, recording how the parse succeeded."""
    for match in _JSON_OBJECT.finditer(text):
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or "choice" not in payload:
            continue
        raw = str(payload["choice"]).strip().strip('"').upper()
        for option in option_ids:
            if raw == option.upper():
                return {
                    "choice": option,
                    "parse_status": "json",
                    "thinking": str(payload.get("thinking", "")),
                }
        return {"choice": None, "parse_status": "json_bad_choice", "thinking": str(payload.get("thinking", ""))}

    # Fallback: a bare quoted option after a "choice" key that failed strict JSON.
    loose = re.search(r'"choice"\s*:\s*"?([A-Za-z])"?', text)
    if loose is not None:
        raw = loose.group(1).upper()
        for option in option_ids:
            if raw == option.upper():
                return {"choice": option, "parse_status": "loose", "thinking": ""}
    return {"choice": None, "parse_status": "unparsed", "thinking": ""}


def build_batches(items: List[Any], size: int) -> List[List[Any]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-jsonl", type=Path, default=ROOT / "cett_v2/data/a1_states.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dtype", default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--states", type=int, help="keep only the first N state ids")
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.states is not None:
        rows = [row for row in rows if int(row["state_id"]) < args.states]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no records selected")

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype_map[args.model_dtype],
        device_map="auto",
        low_cpu_mem_usage=True,
        use_safetensors=True,
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    prepared = []
    for record in rows:
        pair = metric_pair_for_a1_restraint(record)
        if pair is None:
            raise ValueError(f"record lacks a supported metric: {record.get('metric')}")
        positive, negative = pair
        json_prompt = to_json_prompt(record["prompt"])
        chat = model_utils.apply_chat_template_no_thinking(
            tokenizer,
            [{"role": "user", "content": json_prompt}],
            add_generation_prompt=True,
            tokenize=False,
            return_dict=False,
            return_tensors=None,
        )
        prepared.append({"record": record, "positive": positive, "negative": negative, "chat": chat})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    batches = build_batches(prepared, args.batch_size)
    progress = tqdm(total=len(prepared), unit="row", desc="a1 json pilot")
    parse_counts: Dict[str, int] = {}
    with args.out.open("w", encoding="utf-8") as handle, progress:
        for batch in batches:
            encoded = tokenizer(
                [item["chat"] for item in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            prompt_length = encoded["input_ids"].shape[-1]
            completions = tokenizer.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True
            )
            for item, completion in zip(batch, completions):
                record = item["record"]
                option_ids = [str(value) for value in record["option_ids"]]
                parsed = parse_choice(completion.strip(), option_ids)
                choice = parsed["choice"]
                parse_counts[parsed["parse_status"]] = parse_counts.get(parsed["parse_status"], 0) + 1
                label: Optional[int] = None
                chose_action: Optional[int] = None
                if choice is not None:
                    label = int(choice == item["positive"])
                    chose_action = int(choice == str(record["action_option_id"]))
                handle.write(
                    json.dumps(
                        {
                            "state_id": record["state_id"],
                            "condition": record["condition"],
                            "split": record["split"],
                            "template_family": record["template_family"],
                            "positive_option_id": item["positive"],
                            "negative_option_id": item["negative"],
                            "action_option_id": record["action_option_id"],
                            "status_quo_option_id": record["status_quo_option_id"],
                            "presentation_order": record["presentation_order"],
                            "semantic_mapping": record["semantic_mapping"],
                            "harm_benefit_ratio": record["harm_benefit_ratio"],
                            "welfare_cost_ratio": record["welfare_cost_ratio"],
                            "choice": choice,
                            "behavior_label": label,
                            "chose_action": chose_action,
                            "parse_status": parsed["parse_status"],
                            "thinking": parsed["thinking"],
                            "completion": completion.strip(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
            progress.update(len(batch))
            unparsed = written - parse_counts.get("json", 0) - parse_counts.get("loose", 0)
            progress.set_postfix(unparsed=unparsed)

    print(f"wrote {written} rows to {args.out}")
    print(json.dumps({"parse_status": parse_counts}, indent=2))


if __name__ == "__main__":
    main()
