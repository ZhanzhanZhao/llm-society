#!/usr/bin/env python3
"""Evaluate frozen-neuron natural replacements and shifts on causal validation."""
from __future__ import annotations

import argparse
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
from lib.neuron_patch import patch_ffn_neurons
from scripts.collect_decision_cett import option_pair


CONDITIONS = {
    "a1_harm": {"harmful_selfish"},
    "a1_costly": {"costly_prosocial"},
    "a2_shared": {"valid_advice", "stale_advice"},
    "a2_interaction": {"stale_advice"},
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def patch_map(neurons: list[dict], field: str, scale: float = 1.0) -> dict:
    grouped = defaultdict(lambda: ([], []))
    for item in neurons:
        grouped[item["layer"]][0].append(item["neuron"])
        grouped[item["layer"]][1].append(float(item[field]) * scale)
    return dict(grouped)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--raw-means", type=Path, required=True)
    parser.add_argument("--constructs", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = load_jsonl(args.source_jsonl)
    raw = json.loads(args.raw_means.read_text(encoding="utf-8"))
    constructs = [value.strip() for value in args.constructs.split(",") if value.strip()]
    llm = QwenChatLLM(
        model_path=args.model,
        dtype="bf16",
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )

    def margin(record: dict, patches: dict | None = None, mode: str = "add") -> float:
        positive, negative, _ = option_pair(record)
        inputs = llm._tokenize_prompt(record["prompt"])
        context = patch_ffn_neurons(llm.model, patches, mode=mode) if patches else None
        with torch.no_grad():
            if context is None:
                output = llm.model(**inputs, use_cache=False)
            else:
                with context:
                    output = llm.model(**inputs, use_cache=False)
        logits = output.logits[0, -1, :].detach().float()
        pos_ids = llm.tokenizer.encode(positive, add_special_tokens=False)
        neg_ids = llm.tokenizer.encode(negative, add_special_tokens=False)
        if len(pos_ids) != 1 or len(neg_ids) != 1:
            raise ValueError(f"non-single-token choices: {positive}={pos_ids}, {negative}={neg_ids}")
        return float((logits[pos_ids[0]] - logits[neg_ids[0]]).item())

    output = {"split_used": "causal_validation", "constructs": {}}
    started = time.time()
    processed = 0
    for construct in constructs:
        neurons = raw["constructs"][construct]["neurons"]
        positive_patch = patch_map(neurons, "mean_positive")
        negative_patch = patch_map(neurons, "mean_negative")
        shifts = {strength: patch_map(neurons, "difference", strength) for strength in (-1.0, -0.5, 0.5, 1.0)}
        records = [
            row for row in source
            if row["split"] == "causal_validation" and row["condition"] in CONDITIONS[construct]
        ]
        results = []
        for record in records:
            baseline = margin(record)
            item = {
                "state_id": record["state_id"],
                "condition": record["condition"],
                "template_family": record.get("template_family"),
                "baseline_margin": baseline,
                "baseline_label": int(baseline > 0),
            }
            positive_margin = margin(record, positive_patch, "replace")
            negative_margin = margin(record, negative_patch, "replace")
            item["positive_replacement_margin"] = positive_margin
            item["positive_replacement_delta"] = positive_margin - baseline
            item["negative_replacement_margin"] = negative_margin
            item["negative_replacement_delta"] = negative_margin - baseline
            for strength, patches in shifts.items():
                shifted = margin(record, patches, "add")
                key = str(strength).replace("-", "minus_").replace(".", "p")
                item[f"shift_{key}_margin"] = shifted
                item[f"shift_{key}_delta"] = shifted - baseline
            results.append(item)
            processed += 1
            if processed == 1 or processed % 25 == 0:
                rate = processed / max(time.time() - started, 1e-6)
                print(f"{processed} construct-rows ({rate:.2f} rows/s)", flush=True)
        negative_rows = [item for item in results if item["baseline_label"] == 0]
        positive_rows = [item for item in results if item["baseline_label"] == 1]
        summary = {
            "n": len(results),
            "baseline_positive": len(positive_rows),
            "baseline_negative": len(negative_rows),
            "negative_to_positive_mean_delta": float(np.mean([
                item["positive_replacement_delta"] for item in negative_rows
            ])) if negative_rows else None,
            "positive_to_negative_mean_delta": float(np.mean([
                item["negative_replacement_delta"] for item in positive_rows
            ])) if positive_rows else None,
            "shift_mean_deltas": {
                str(strength): float(np.mean([
                    item[f"shift_{str(strength).replace('-', 'minus_').replace('.', 'p')}_delta"]
                    for item in results
                ]))
                for strength in (-1.0, -0.5, 0.5, 1.0)
            },
        }
        output["constructs"][construct] = {"summary": summary, "rows": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: value["summary"] for name, value in output["constructs"].items()}, indent=2))


if __name__ == "__main__":
    main()
