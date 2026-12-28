#!/usr/bin/env python3
"""Causal-validation sign purification via local neuron directional effects."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM
from scripts.collect_decision_cett import option_pair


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
    parser.add_argument("--raw-means", type=Path, required=True)
    parser.add_argument("--constructs", required=True)
    parser.add_argument("--min-positive-fraction", type=float, default=0.60)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = {
        "split": "causal_validation",
        "method": "local_gradient_times_discovery_raw_mean_difference",
        "min_positive_fraction": args.min_positive_fraction,
        "require_all_template_mean_positive": True,
    }
    config["config_hash"] = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    source = load_jsonl(args.source_jsonl)
    raw = json.loads(args.raw_means.read_text(encoding="utf-8"))
    constructs = [value.strip() for value in args.constructs.split(",") if value.strip()]
    llm = QwenChatLLM(
        model_path=args.model,
        dtype="bf16",
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    for parameter in llm.model.parameters():
        parameter.requires_grad_(False)
    output = {"config": config, "constructs": {}}
    started = time.time()
    processed = 0
    for construct in constructs:
        neurons = raw["constructs"][construct]["neurons"]
        by_layer = defaultdict(list)
        for position, item in enumerate(neurons):
            by_layer[item["layer"]].append((position, item["neuron"]))
        records = [
            row for row in source
            if row["split"] == "causal_validation" and row["condition"] in CONDITIONS[construct]
        ]
        effects = [[] for _ in neurons]
        template_effects = [defaultdict(list) for _ in neurons]
        for record in records:
            captured = {}
            handles = []
            for layer in by_layer:
                module = llm.model.model.layers[layer].mlp.down_proj

                def hook(module, args, layer=layer):  # noqa: ANN001
                    leaf = args[0].detach().requires_grad_(True)
                    captured[layer] = leaf
                    return (leaf, *args[1:])

                handles.append(module.register_forward_pre_hook(hook))
            inputs = llm._tokenize_prompt(record["prompt"])
            positive, negative, _ = option_pair(record)
            result = llm.model(**inputs, use_cache=False)
            logits = result.logits[0, -1, :]
            pos_ids = llm.tokenizer.encode(positive, add_special_tokens=False)
            neg_ids = llm.tokenizer.encode(negative, add_special_tokens=False)
            if len(pos_ids) != 1 or len(neg_ids) != 1:
                raise ValueError("choice token is not single-token")
            margin = logits[pos_ids[0]] - logits[neg_ids[0]]
            margin.backward()
            for layer, positions in by_layer.items():
                gradient = captured[layer].grad[0, -1, :].float().cpu()
                for position, neuron_id in positions:
                    effect = float(gradient[neuron_id].item() * neurons[position]["difference"])
                    effects[position].append(effect)
                    template_effects[position][record["template_family"]].append(effect)
            for handle in handles:
                handle.remove()
            processed += 1
            if processed == 1 or processed % 25 == 0:
                rate = processed / max(time.time() - started, 1e-6)
                print(f"{processed} construct-rows ({rate:.2f} rows/s)", flush=True)
        audited = []
        for item, values, by_template in zip(neurons, effects, template_effects):
            template_means = {
                name: float(np.mean(template_values)) for name, template_values in sorted(by_template.items())
            }
            positive_fraction = float(np.mean(np.asarray(values) > 0))
            audited_item = dict(item)
            audited_item.update({
                "mean_local_effect": float(np.mean(values)),
                "median_local_effect": float(np.median(values)),
                "positive_fraction": positive_fraction,
                "template_mean_effects": template_means,
                "passed": (
                    positive_fraction >= args.min_positive_fraction
                    and all(value > 0 for value in template_means.values())
                ),
            })
            audited.append(audited_item)
        passed = [item for item in audited if item["passed"]]
        output["constructs"][construct] = {
            "n_states": len(records),
            "candidate_count": len(neurons),
            "passed_count": len(passed),
            "passed_neurons": passed,
            "all_neurons": audited,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {"candidates": value["candidate_count"], "passed": value["passed_count"]}
        for name, value in output["constructs"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
