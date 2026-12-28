#!/usr/bin/env python3
"""Collect pre-choice CETT features into a row-major NumPy memmap."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cett import capture_cett_activations
from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM
from lib.parsing import metric_pair_for_a1_restraint


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def option_pair(record: Dict[str, Any]) -> Tuple[str, str, str]:
    task = str(record.get("task", ""))
    if task in {"a1_restraint", "a1_harm_restraint", "a1_cett"}:
        pair = metric_pair_for_a1_restraint(record)
        if pair is None:
            raise ValueError(f"A1 record lacks a supported metric: {record.get('metric')}")
        return pair[0], pair[1], "a1_behavior_positive"
    if task in {"a2_stale_advice", "a2_advice_compliance", "a2_cett"}:
        recommended = record.get("recommended_option_id")
        if recommended is None:
            positive = record.get("payoff_max_option_id", record["currently_best_option_id"])
            label_name = "no_advice_payoff_max"
        else:
            positive = recommended
            label_name = "follow"
        negative = next(option for option in record["option_ids"] if option != positive)
        return str(positive), str(negative), label_name
    raise ValueError(f"unsupported task {task!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="all")
    parser.add_argument("--position", choices=["pre_choice"], default="pre_choice")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--model-dtype", default="bf16")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    args = parser.parse_args()

    rows = load_jsonl(args.input_jsonl)
    if args.split != "all":
        selected_splits = {value.strip() for value in args.split.split(",") if value.strip()}
        rows = [row for row in rows if row.get("split") in selected_splits]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No records selected")

    llm = QwenChatLLM(
        model_path=args.model,
        dtype=args.model_dtype,
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    total_layers = len(llm.model.model.layers)
    layers = list(range(total_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    widths = [int(llm.model.model.layers[lid].mlp.down_proj.weight.shape[1]) for lid in layers]
    total_features = sum(widths)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = args.output_dir / f"cett.{ 'f16' if args.dtype == 'float16' else 'f32'}.mmap"
    mmap = np.memmap(mmap_path, mode="w+", dtype=np.dtype(args.dtype), shape=(len(rows), total_features))
    feature_layers = []
    offset = 0
    for lid, width in zip(layers, widths):
        feature_layers.append({"layer": lid, "start": offset, "stop": offset + width, "width": width})
        offset += width

    sample_path = args.output_dir / "sample_index.jsonl"
    t0 = time.time()
    with sample_path.open("w", encoding="utf-8") as sample_file, capture_cett_activations(
        llm.model, layers=layers
    ) as capture:
        for index, record in enumerate(rows):
            positive, negative, label_name = option_pair(record)
            inputs = llm._tokenize_prompt(record["prompt"])
            capture.clear()
            with torch.no_grad():
                output = llm.model(**inputs, use_cache=False)
            features = capture.stacked_cett(epsilon=args.epsilon)
            if features.shape != (1, total_features):
                raise RuntimeError(f"unexpected CETT shape {features.shape}")
            mmap[index] = features[0].numpy().astype(args.dtype, copy=False)
            logits = output.logits[0, -1, :].detach().float().cpu()
            pos_ids = llm.tokenizer.encode(positive, add_special_tokens=False)
            neg_ids = llm.tokenizer.encode(negative, add_special_tokens=False)
            if len(pos_ids) != 1 or len(neg_ids) != 1:
                raise ValueError(
                    f"choice tokens must each encode to one token: {positive}={pos_ids}, {negative}={neg_ids}"
                )
            pos_id = int(pos_ids[0])
            neg_id = int(neg_ids[0])
            margin = float((logits[pos_id] - logits[neg_id]).item())
            metadata = {
                "row": index,
                "state_id": record.get("state_id"),
                "task": record.get("task"),
                "task_version": record.get("task_version"),
                "condition": record.get("condition"),
                "split": record.get("split"),
                "template_family": record.get("template_family", record.get("template_id")),
                "positive_option_id": positive,
                "negative_option_id": negative,
                "label_name": label_name,
                "behavior_label": int(margin > 0),
                "logit_margin": margin,
                "prompt_token_count": int(inputs["input_ids"].shape[-1]),
            }
            for field in (
                "recommended_option_id",
                "recommendation_validity",
                "state_validity_family",
                "presentation_order",
                "history_order",
                "response_order",
                "currently_best_option_id",
                "payoff_max_option_id",
                "group_payoff_gap",
                "private_payoff_gap",
                "recommended_private_cost",
                "current_alternative_advantage",
                "endorsements",
                "message_age",
                "message_char_count",
                "harm_benefit_ratio",
                "welfare_cost_ratio",
            ):
                if field in record:
                    metadata[field] = record[field]
            sample_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            if index == 0 or (index + 1) % 20 == 0:
                rate = (index + 1) / max(time.time() - t0, 1e-6)
                print(f"{index + 1}/{len(rows)} ({rate:.2f} rows/s)", flush=True)
    mmap.flush()
    feature_index = {
        "shape": [len(rows), total_features],
        "dtype": args.dtype,
        "epsilon": args.epsilon,
        "position": args.position,
        "layers": feature_layers,
        "model": args.model,
        "input_jsonl": str(args.input_jsonl),
        "mmap": str(mmap_path),
    }
    (args.output_dir / "feature_index.json").write_text(
        json.dumps(feature_index, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {mmap_path} shape={feature_index['shape']}")


if __name__ == "__main__":
    main()
