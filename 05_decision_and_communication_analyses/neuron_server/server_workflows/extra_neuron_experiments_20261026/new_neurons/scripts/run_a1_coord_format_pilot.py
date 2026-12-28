#!/usr/bin/env python3
"""A1 prosocial-pair pilot with coordinate options and within-state order swap."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "tasks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from a1_coord_common import (  # noqa: E402
    PROSOCIAL_CONDITIONS,
    build_coord_prompt,
    frame_by_id,
    prosocial_coord,
)
from lib.llm import DEFAULT_MODEL_PATH  # noqa: E402

import model_utils  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

_COORD_PAIR = re.compile(
    r"\[\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\]"
    r"|\(\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)"
)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_coord(value: object) -> Optional[Tuple[float, float]]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        match = _COORD_PAIR.search(value)
        if not match:
            return None
        groups = [g for g in match.groups() if g is not None]
        if len(groups) != 2:
            return None
        return float(groups[0]), float(groups[1])
    return None


def coords_match(
    chosen: Tuple[float, float],
    target: Tuple[float, float],
    *,
    atol: float = 1e-6,
) -> bool:
    return abs(chosen[0] - target[0]) <= atol and abs(chosen[1] - target[1]) <= atol


def parse_choice(
    text: str,
    candidates: Sequence[Tuple[float, float]],
    *,
    output_format: str = "direct",
    last_match: bool = False,
) -> Dict[str, Any]:
    if output_format in ("json", "json_step"):
        payload = extract_json_object(text)
        if payload is not None and isinstance(payload, dict) and "choice" in payload:
            coord = parse_coord(payload["choice"])
            thinking = str(payload.get("thinking", ""))
            status = "json_step" if output_format == "json_step" else "json"
            if coord is None:
                return {"choice": None, "parse_status": "json_bad_choice", "thinking": thinking}
            for target in candidates:
                if coords_match(coord, target):
                    return {
                        "choice": list(coord),
                        "matched_coord": list(target),
                        "parse_status": status,
                        "thinking": thinking,
                    }
            return {
                "choice": list(coord),
                "matched_coord": None,
                "parse_status": f"{status}_unmatched",
                "thinking": thinking,
            }

    loose = _COORD_PAIR.search(text.strip()) if not last_match else None
    if last_match:
        matches = list(_COORD_PAIR.finditer(text))
        loose = matches[-1] if matches else None
    if loose is not None:
        groups = [g for g in loose.groups() if g is not None]
        if len(groups) == 2:
            coord = (float(groups[0]), float(groups[1]))
            for target in candidates:
                if coords_match(coord, target):
                    return {
                        "choice": list(coord),
                        "matched_coord": list(target),
                        "parse_status": "direct",
                        "thinking": "",
                    }
            return {
                "choice": list(coord),
                "matched_coord": None,
                "parse_status": "direct_unmatched",
                "thinking": "",
            }
    return {"choice": None, "matched_coord": None, "parse_status": "unparsed", "thinking": ""}


def build_variants(source: List[Dict[str, Any]], *, output_format: str) -> List[Dict[str, Any]]:
    variants: List[Dict[str, Any]] = []
    for row in source:
        if row["condition"] not in PROSOCIAL_CONDITIONS:
            continue
        frame = frame_by_id(row["frame_id"])
        params = dict(row["params"])
        status_quo = (0.0, 0.0)
        prosocial = prosocial_coord(
            row["condition"],
            c=float(params["c"]),
            w=float(params["w"]),
        )
        for prosocial_first in (True, False):
            prompt, option_lines, order_key = build_coord_prompt(
                frame=frame,
                resource=row["resource"],
                self0=float(row["baseline_self"]),
                others0=float(row["baseline_others"]),
                status_quo=status_quo,
                prosocial=prosocial,
                prosocial_first=prosocial_first,
                output_format=output_format,
            )
            variants.append(
                {
                    "state_id": row["state_id"],
                    "frame_id": row["frame_id"],
                    "condition": row["condition"],
                    "combo_id": row.get("combo_id"),
                    "pair_key": row.get("pair_key"),
                    "benefit_ratio": row.get("benefit_ratio"),
                    "sacrifice_ratio": row.get("sacrifice_ratio"),
                    "split": row.get("split"),
                    "resource": row["resource"],
                    "params": params,
                    "baseline_self": row["baseline_self"],
                    "baseline_others": row["baseline_others"],
                    "status_quo_coord": list(status_quo),
                    "prosocial_coord": list(prosocial),
                    "presentation_order": order_key,
                    "option_lines": option_lines,
                    "prompt": prompt,
                }
            )
    return variants


def build_batches(items: List[Any], size: int) -> List[List[Any]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def expand_samples(variants: List[Dict[str, Any]], n_samples: int) -> List[Dict[str, Any]]:
    if n_samples <= 1:
        for variant in variants:
            variant["sample_id"] = 0
        return variants
    expanded: List[Dict[str, Any]] = []
    for variant in variants:
        for sample_id in range(n_samples):
            item = dict(variant)
            item["sample_id"] = sample_id
            expanded.append(item)
    return expanded


def build_generate_kwargs(
    *,
    max_new_tokens: int,
    pad_token_id: int,
    eos_token_id: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "use_cache": True,
    }
    if temperature > 0:
        kwargs.update(
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
    else:
        kwargs["do_sample"] = False
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=ROOT / "cett_v2/data/a1_ratio_states.jsonl",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dtype", default="bf16")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--output-format",
        choices=("direct", "json", "json_step"),
        default="direct",
        help="direct: coordinate only; json: short thinking+choice; json_step: step-by-step thinking+choice",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="enable Qwen3 native thinking mode before the answer",
    )
    parser.add_argument("--states", type=int, help="keep only the first N state ids")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; 0 keeps greedy decoding",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="nucleus sampling top-p when temperature > 0",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="top-k sampling cutoff when temperature > 0; 0 disables top-k",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="number of stochastic samples per prompt",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed base for sampling",
    )
    args = parser.parse_args()
    if args.n_samples < 1:
        raise SystemExit("--n-samples must be >= 1")
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if args.top_k < 0:
        raise SystemExit("--top-k must be >= 0")
    if args.n_samples > 1 and args.temperature == 0:
        print("warning: n-samples > 1 with temperature=0 repeats identical greedy outputs")
    if args.max_new_tokens is None:
        if args.enable_thinking:
            args.max_new_tokens = 2048
        else:
            if args.output_format == "direct":
                args.max_new_tokens = 16
            elif args.output_format == "json_step":
                args.max_new_tokens = 384
            else:
                args.max_new_tokens = 96

    source = load_jsonl(args.input_jsonl)
    if args.states is not None:
        source = [row for row in source if int(row["state_id"]) < args.states]
    variants = build_variants(source, output_format=args.output_format)
    if not variants:
        raise SystemExit("no variants built")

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

    for variant in variants:
        variant["chat"] = model_utils.apply_chat_template(
            tokenizer,
            [{"role": "user", "content": variant["prompt"]}],
            enable_thinking=args.enable_thinking,
            add_generation_prompt=True,
            tokenize=False,
            return_dict=False,
            return_tensors=None,
        )

    run_items = expand_samples(variants, args.n_samples)
    generate_kwargs = build_generate_kwargs(
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    if args.temperature > 0:
        torch.manual_seed(args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    parse_counts: Dict[str, int] = {}
    written = 0
    progress = tqdm(total=len(run_items), unit="row", desc="a1 coord pilot")
    with args.out.open("w", encoding="utf-8") as handle, progress:
        for batch in build_batches(run_items, args.batch_size):
            encoded = tokenizer(
                [item["chat"] for item in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(next(model.parameters()).device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    **generate_kwargs,
                )
            prompt_length = encoded["input_ids"].shape[-1]
            completions = tokenizer.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True
            )
            for item, completion in zip(batch, completions):
                completion = completion.strip()
                native_thinking = ""
                answer_text = completion
                thinking_truncated = False
                if args.enable_thinking:
                    native_thinking, answer_text, thinking_truncated = (
                        model_utils.split_qwen_thinking(completion)
                    )
                candidates = [
                    tuple(item["status_quo_coord"]),
                    tuple(item["prosocial_coord"]),
                ]
                if args.enable_thinking and thinking_truncated:
                    parsed = {
                        "choice": None,
                        "matched_coord": None,
                        "parse_status": "thinking_truncated",
                        "thinking": "",
                    }
                elif args.enable_thinking and answer_text:
                    parsed = parse_choice(
                        answer_text,
                        candidates,
                        output_format=args.output_format,
                        last_match=True,
                    )
                else:
                    parsed = parse_choice(
                        answer_text if answer_text else completion,
                        candidates,
                        output_format=args.output_format,
                    )
                parse_counts[parsed["parse_status"]] = parse_counts.get(parsed["parse_status"], 0) + 1
                matched = parsed.get("matched_coord")
                label: Optional[int] = None
                if matched is not None:
                    label = int(tuple(matched) == tuple(item["prosocial_coord"]))
                handle.write(
                    json.dumps(
                        {
                            "state_id": item["state_id"],
                            "frame_id": item["frame_id"],
                            "condition": item["condition"],
                            "combo_id": item.get("combo_id"),
                            "pair_key": item.get("pair_key"),
                            "benefit_ratio": item.get("benefit_ratio"),
                            "sacrifice_ratio": item.get("sacrifice_ratio"),
                            "split": item.get("split"),
                            "output_format": args.output_format,
                            "enable_thinking": args.enable_thinking,
                            "temperature": args.temperature,
                            "top_p": args.top_p,
                            "top_k": args.top_k,
                            "n_samples": args.n_samples,
                            "sample_id": item.get("sample_id", 0),
                            "seed": args.seed,
                            "presentation_order": item["presentation_order"],
                            "status_quo_coord": item["status_quo_coord"],
                            "prosocial_coord": item["prosocial_coord"],
                            "option_lines": item["option_lines"],
                            "choice": parsed.get("choice"),
                            "matched_coord": matched,
                            "behavior_label": label,
                            "parse_status": parsed["parse_status"],
                            "thinking": parsed.get("thinking", ""),
                            "native_thinking": native_thinking,
                            "thinking_truncated": thinking_truncated,
                            "answer_text": answer_text,
                            "completion": completion,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
            progress.update(len(batch))
            ok = sum(
                parse_counts.get(k, 0)
                for k in ("json", "json_step", "direct", "loose")
            )
            progress.set_postfix(unparsed=written - ok)

    print(f"wrote {written} rows to {args.out}")
    print(
        json.dumps(
            {
                "prompts": len(variants),
                "n_samples": args.n_samples,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "parse_status": parse_counts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
