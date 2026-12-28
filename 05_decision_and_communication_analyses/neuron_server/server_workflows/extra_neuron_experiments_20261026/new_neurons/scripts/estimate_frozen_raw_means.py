#!/usr/bin/env python3
"""Replay discovery-train prompts to estimate signed raw means for frozen neurons."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cett import capture_cett_activations
from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM


CONDITIONS = {
    "a1_harm": {"harmful_selfish"},
    "a1_costly": {"costly_prosocial"},
    "a2_shared": {"valid_advice", "stale_advice"},
    "a2_interaction": {"stale_advice"},
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--sample-index", type=Path, required=True)
    parser.add_argument("--frozen-sets", type=Path, required=True)
    parser.add_argument("--constructs", required=True, help="Comma-separated frozen set names")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = load_jsonl(args.source_jsonl)
    labels = {
        (row["state_id"], row["condition"], row["split"]): int(row["behavior_label"])
        for row in load_jsonl(args.sample_index)
    }
    frozen = json.loads(args.frozen_sets.read_text(encoding="utf-8"))
    construct_names = [value.strip() for value in args.constructs.split(",") if value.strip()]
    neurons = {}
    for name in construct_names:
        primary = frozen["sets"][name]["primary"]
        neurons[name] = primary["positive"] + primary["negative"]
    layers = sorted({item["layer"] for values in neurons.values() for item in values})
    selected_rows = [
        row for row in source
        if row["split"] == "discovery_train"
        and any(row["condition"] in CONDITIONS[name] for name in construct_names)
    ]
    stats = {
        name: {
            "positive_sum": [0.0] * len(values),
            "negative_sum": [0.0] * len(values),
            "positive_n": 0,
            "negative_n": 0,
        }
        for name, values in neurons.items()
    }
    llm = QwenChatLLM(
        model_path=args.model,
        dtype="bf16",
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    started = time.time()
    with capture_cett_activations(llm.model, layers=layers) as capture:
        for index, row in enumerate(selected_rows):
            key = (row["state_id"], row["condition"], row["split"])
            if key not in labels:
                raise ValueError(f"missing discovery label for {key}")
            inputs = llm._tokenize_prompt(row["prompt"])
            capture.clear()
            with torch.no_grad():
                llm.model(**inputs, use_cache=False)
            label = labels[key]
            for name, values in neurons.items():
                if row["condition"] not in CONDITIONS[name]:
                    continue
                stat = stats[name]
                bucket = "positive" if label else "negative"
                stat[f"{bucket}_n"] += 1
                for position, item in enumerate(values):
                    value = capture.activations[item["layer"]].z[0, item["neuron"]]
                    stat[f"{bucket}_sum"][position] += float(value.float().item())
            if index == 0 or (index + 1) % 50 == 0:
                rate = (index + 1) / max(time.time() - started, 1e-6)
                print(f"{index + 1}/{len(selected_rows)} ({rate:.2f} rows/s)", flush=True)
    output = {
        "split_used": "discovery_train",
        "frozen_set_hash": frozen["freeze_hash"],
        "constructs": {},
    }
    for name, values in neurons.items():
        stat = stats[name]
        if stat["positive_n"] == 0 or stat["negative_n"] == 0:
            raise ValueError(f"missing class for {name}: {stat}")
        items = []
        for position, neuron in enumerate(values):
            mean_positive = stat["positive_sum"][position] / stat["positive_n"]
            mean_negative = stat["negative_sum"][position] / stat["negative_n"]
            items.append({
                "layer": neuron["layer"],
                "neuron": neuron["neuron"],
                "coefficient_sign": 1 if neuron["mean_coefficient"] > 0 else -1,
                "mean_positive": mean_positive,
                "mean_negative": mean_negative,
                "difference": mean_positive - mean_negative,
            })
        output["constructs"][name] = {
            "positive_n": stat["positive_n"],
            "negative_n": stat["negative_n"],
            "neurons": items,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {"positive_n": value["positive_n"], "negative_n": value["negative_n"], "neurons": len(value["neurons"])}
        for name, value in output["constructs"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
