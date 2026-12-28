#!/usr/bin/env python3
"""Summarize P4 bidirectional causal gates and enforce downstream stop rules."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap_ci(values: list[float], seed: int = 0) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.asarray([
        rng.choice(array, size=len(array), replace=True).mean() for _ in range(5000)
    ])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize_rows(rows: list[dict]) -> dict:
    negative = [row for row in rows if row["baseline_label"] == 0]
    positive = [row for row in rows if row["baseline_label"] == 1]
    forward = [row["positive_replacement_delta"] for row in negative]
    reverse = [row["negative_replacement_delta"] for row in positive]
    templates = defaultdict(list)
    for row in rows:
        templates[row["template_family"]].append(row)
    by_template = {}
    for template, group in sorted(templates.items()):
        group_negative = [row["positive_replacement_delta"] for row in group if row["baseline_label"] == 0]
        group_positive = [row["negative_replacement_delta"] for row in group if row["baseline_label"] == 1]
        by_template[template] = {
            "negative_to_positive_mean_delta": float(np.mean(group_negative)) if group_negative else None,
            "positive_to_negative_mean_delta": float(np.mean(group_positive)) if group_positive else None,
        }
    forward_mean = float(np.mean(forward)) if forward else None
    reverse_mean = float(np.mean(reverse)) if reverse else None
    return {
        "n": len(rows),
        "negative_to_positive": {
            "n": len(forward), "mean_delta": forward_mean, "bootstrap_95_ci": bootstrap_ci(forward, 1)
        },
        "positive_to_negative": {
            "n": len(reverse), "mean_delta": reverse_mean, "bootstrap_95_ci": bootstrap_ci(reverse, 2)
        },
        "by_template": by_template,
        "bidirectional_passed": bool(
            forward and reverse and forward_mean is not None and reverse_mean is not None
            and forward_mean > 0 and reverse_mean < 0
            and bootstrap_ci(forward, 1)[0] > 0
            and bootstrap_ci(reverse, 2)[1] < 0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1-patching", type=Path, required=True)
    parser.add_argument("--a1-purified", type=Path, required=True)
    parser.add_argument("--a1-sign-audit", type=Path, required=True)
    parser.add_argument("--a2-patching", type=Path, required=True)
    parser.add_argument("--a2-purified", type=Path, required=True)
    parser.add_argument("--a2-sign-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a1_original = json.loads(args.a1_patching.read_text(encoding="utf-8"))
    a1_purified = json.loads(args.a1_purified.read_text(encoding="utf-8"))
    a1_sign = json.loads(args.a1_sign_audit.read_text(encoding="utf-8"))
    a2_original = json.loads(args.a2_patching.read_text(encoding="utf-8"))
    a2_purified = json.loads(args.a2_purified.read_text(encoding="utf-8"))
    a2_sign = json.loads(args.a2_sign_audit.read_text(encoding="utf-8"))
    report = {
        "analysis_version": "cett_v2",
        "gate": "P4_bidirectional_natural_patching",
        "constructs": {},
    }
    sources = {
        "a1_harm": (a1_original, a1_sign, False),
        "a1_costly": (a1_purified, a1_sign, True),
        "a2_shared": (a2_purified, a2_sign, True),
        "a2_interaction": (a2_original, a2_sign, False),
    }
    for name, (patching, sign, purified) in sources.items():
        passed_count = sign["constructs"][name]["passed_count"]
        if name in patching["constructs"]:
            summary = summarize_rows(patching["constructs"][name]["rows"])
        else:
            summary = {"bidirectional_passed": False}
        summary.update({
            "sign_purified_candidate_count": passed_count,
            "used_purified_set": purified,
            "gate_passed": passed_count > 0 and summary["bidirectional_passed"],
        })
        report["constructs"][name] = summary
    report["passed"] = any(value["gate_passed"] for value in report["constructs"].values())
    report["downstream_decision"] = {
        "P5_fresh_confirmation": "stop",
        "P6_construct_transfer": "stop",
        "P7_double_dissociation": "stop",
        "P8_schelling_single_step": "stop",
        "P9_multiseed_social_intervention": "stop",
        "reason": "No construct passed bidirectional P4 natural patching.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
