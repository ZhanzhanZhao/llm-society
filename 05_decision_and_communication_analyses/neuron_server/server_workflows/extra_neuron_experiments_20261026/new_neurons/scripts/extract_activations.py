#!/usr/bin/env python3
"""Extract last-prompt-token residual activations for consistent behavioral labels."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.llm import DEFAULT_MODEL_PATH, GenerateConfig, QwenChatLLM  # noqa: E402


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="consistency jsonl (a1_consistency.jsonl or a2_consistency.jsonl)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output .pt path",
    )
    p.add_argument("--only-keep", action="store_true", default=True)
    p.add_argument("--include-all", action="store_true", help="ignore keep_for_representation filter")
    p.add_argument("--layers", default="all", help="all or comma list e.g. 8,16,20,24")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()

    rows = _load_jsonl(args.labels)
    if not args.include_all:
        rows = [r for r in rows if r.get("keep_for_representation")]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No rows to extract")

    print(f"Loading model; extracting n={len(rows)}")
    llm = QwenChatLLM(
        model_path=args.model_path,
        dtype=args.dtype,
        generate_cfg=GenerateConfig(max_new_tokens=1, temperature=0.0),
    )
    n_layers = len(llm.model.model.layers)
    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]

    # Store as dict of arrays later; collect lists first
    acts: Dict[int, List[np.ndarray]] = {lid: [] for lid in layers}
    meta: List[Dict[str, Any]] = []

    t0 = time.time()
    for i, rec in enumerate(rows):
        hmap = llm.last_prompt_residuals(rec["prompt"], layers=layers)
        for lid, vec in hmap.items():
            acts[lid].append(vec.numpy())
        meta.append(
            {
                k: rec.get(k)
                for k in (
                    "task", "state_id", "variant_id", "condition", "split",
                    "A", "H", "C", "choice", "consistency",
                    "recommendation_validity", "behavior",
                    "costly_option_id", "baseline_option_id",
                    "currently_best_option_id", "recommended_option_id",
                )
                if k in rec or rec.get(k) is not None
            }
        )
        if (i + 1) % 20 == 0 or i == 0:
            print(f"{i+1}/{len(rows)}  ({(i+1)/(time.time()-t0+1e-6):.2f} it/s)")

    payload = {
        "layers": layers,
        "n": len(rows),
        "hidden_size": int(acts[layers[0]][0].shape[0]),
        "activations": {lid: np.stack(acts[lid], axis=0) for lid in layers},
        "meta": meta,
        "source_labels": str(args.labels),
        "model_path": args.model_path,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"Wrote {args.out}  n={len(rows)} layers={layers[0]}..{layers[-1]}")


if __name__ == "__main__":
    main()
