#!/usr/bin/env python3
"""Verify the vectorized CETT numerator against explicit neuron masking."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cett import compute_cett, explicit_single_neuron_contribution_norm


def run_audit(*, seed: int, trials: int, tolerance: float) -> dict:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    errors = []
    for _ in range(trials):
        d_model = rng.randint(4, 24)
        d_ff = rng.randint(8, 48)
        batch = rng.randint(1, 5)
        weight = torch.randn(d_model, d_ff, generator=generator)
        z = torch.randn(batch, d_ff, generator=generator)
        mlp_output = torch.nn.functional.linear(z, weight)
        values = compute_cett(z, mlp_output, weight)
        neuron = rng.randrange(d_ff)
        explicit = explicit_single_neuron_contribution_norm(z, weight, neuron)
        fast_numerator = values[:, neuron] * mlp_output.float().norm(dim=-1).clamp_min(1e-8)
        rel = (fast_numerator - explicit).abs() / explicit.abs().clamp_min(1e-8)
        errors.append(float(rel.max().item()))
    maximum = max(errors, default=0.0)
    return {
        "audit": "cett_single_neuron_numerator",
        "seed": seed,
        "trials": trials,
        "tolerance": tolerance,
        "max_relative_error": maximum,
        "passed": maximum <= tolerance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run_audit(seed=args.seed, trials=args.trials, tolerance=args.tolerance)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
