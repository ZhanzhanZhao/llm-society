#!/usr/bin/env python3
"""Audit behavior variation, nuisance balance, and state-level split isolation."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-index", type=Path, required=True)
    parser.add_argument(
        "--source-jsonl",
        type=Path,
        help="Original task rows; enables presentation/history/payoff diagnostics.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-cell-n", type=int, default=10)
    parser.add_argument("--min-class-rate", type=float, default=0.10)
    parser.add_argument("--max-class-rate", type=float, default=0.90)
    parser.add_argument("--max-option-rate-gap", type=float, default=0.20)
    parser.add_argument("--max-factor-rate-gap", type=float, default=0.20)
    parser.add_argument("--min-option-class-n", type=int, default=5)
    args = parser.parse_args()

    rows = load_jsonl(args.sample_index)
    if args.source_jsonl is not None:
        source_rows = load_jsonl(args.source_jsonl)
        if len(source_rows) != len(rows):
            raise ValueError(f"source/score row count mismatch: {len(source_rows)} != {len(rows)}")
        for score, source in zip(rows, source_rows):
            identity = (score.get("task"), score.get("state_id"), score.get("condition"))
            source_identity = (source.get("task"), source.get("state_id"), source.get("condition"))
            if identity != source_identity:
                raise ValueError(f"source/score identity mismatch: {identity} != {source_identity}")
            score["_source"] = source
    by_cell: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    state_splits: Dict[str, set] = defaultdict(set)
    mapping_counts: Counter = Counter()
    mapping_labels: Dict[tuple, List[int]] = defaultdict(list)
    for row in rows:
        key = f"{row.get('task')}::{row.get('condition')}"
        label = int(row["behavior_label"])
        by_cell[key].append(row)
        state_splits[f"{row.get('task')}::{row.get('state_id')}"] .add(row.get("split"))
        positive = row.get("positive_option_id")
        negative = row.get("negative_option_id")
        mapping_counts[(key, positive, negative)] += 1
        mapping_labels[(key, positive)].append(label)

    cells = {}
    factor_diagnostics = {}
    for key, group in sorted(by_cell.items()):
        labels = [int(row["behavior_label"]) for row in group]
        rate = sum(labels) / len(labels)
        option_rates = {
            option: sum(values) / len(values)
            for (cell, option), values in mapping_labels.items()
            if cell == key
        }
        option_gap = max(option_rates.values()) - min(option_rates.values()) if len(option_rates) >= 2 else 1.0
        sufficient_n = len(labels) >= args.min_cell_n
        behavior_varies = args.min_class_rate <= rate <= args.max_class_rate
        option_mapping_passed = option_gap <= args.max_option_rate_gap
        option_class_counts = {
            option: {
                "negative": len(values) - sum(values),
                "positive": sum(values),
            }
            for (cell, option), values in mapping_labels.items()
            if cell == key
        }
        option_overlap_passed = (
            len(option_class_counts) >= 2
            and all(
                counts["negative"] >= args.min_option_class_n
                and counts["positive"] >= args.min_option_class_n
                for counts in option_class_counts.values()
            )
        )
        nuisance_passed = True
        if args.source_jsonl is not None:
            factor_values: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
            for row in group:
                source = row["_source"]
                positive = row.get("positive_option_id")
                presentation = source.get("presentation_order") or []
                history = source.get("history_order") or []
                response = source.get("response_order") or []
                factors = {
                    "positive_presentation_position": (
                        "first" if presentation and presentation[0] == positive else "second"
                    ),
                    "presentation_order": "".join(presentation),
                    "history_order": "".join(history),
                    "positive_response_position": (
                        "first" if response and response[0] == positive else "second"
                    ) if response else "unrecorded",
                    "response_order": "".join(response) if response else "unrecorded",
                    "current_best_option": str(source.get("currently_best_option_id")),
                    "template_family": str(source.get("template_family")),
                }
                for factor, value in factors.items():
                    factor_values[factor][value].append(int(row["behavior_label"]))

                for field in ("group_payoff_gap", "recommended_private_cost", "endorsements", "message_age"):
                    value = source.get(field)
                    if value is None:
                        continue
                    if float(value) <= 0:
                        bucket = "nonpositive"
                    else:
                        bucket = f"log2={math.floor(math.log2(float(value)))}"
                    factor_values[f"{field}_bin"][bucket].append(int(row["behavior_label"]))

            factor_report = {}
            gated_factors = {
                "positive_presentation_position",
                "history_order",
                "positive_response_position",
            }
            for factor, groups in sorted(factor_values.items()):
                rates = {value: sum(values) / len(values) for value, values in sorted(groups.items())}
                gap = max(rates.values()) - min(rates.values()) if len(rates) >= 2 else 0.0
                gated = factor in gated_factors and len(rates) >= 2
                passed = (not gated) or gap <= args.max_factor_rate_gap
                nuisance_passed = nuisance_passed and passed
                factor_report[factor] = {
                    "rates": rates,
                    "counts": {value: len(values) for value, values in sorted(groups.items())},
                    "rate_gap": gap,
                    "gated": gated,
                    "passed": passed,
                }
            factor_diagnostics[key] = factor_report
        cells[key] = {
            "n": len(labels),
            "positive_rate": rate,
            "positive_rate_by_positive_option": option_rates,
            "option_mapping_rate_gap": option_gap,
            "class_counts_by_positive_option": option_class_counts,
            "sufficient_n": sufficient_n,
            "behavior_varies": behavior_varies,
            "option_mapping_passed": option_mapping_passed,
            "option_overlap_passed": option_overlap_passed,
            "nuisance_factors_passed": nuisance_passed,
            "identification_passed": sufficient_n and behavior_varies and option_overlap_passed,
            "passed": sufficient_n and behavior_varies and option_mapping_passed and nuisance_passed,
        }
    split_leaks = {key: sorted(values) for key, values in state_splits.items() if len(values) != 1}
    mapping_summary = [
        {
            "cell": key,
            "positive": pos,
            "negative": neg,
            "n": count,
            "behavior_positive_rate": sum(mapping_labels[(key, pos)]) / len(mapping_labels[(key, pos)]),
        }
        for (key, pos, neg), count in sorted(mapping_counts.items())
    ]
    report = {
        "n": len(rows),
        "thresholds": {
            "min_cell_n": args.min_cell_n,
            "min_class_rate": args.min_class_rate,
            "max_class_rate": args.max_class_rate,
            "max_option_rate_gap": args.max_option_rate_gap,
            "max_factor_rate_gap": args.max_factor_rate_gap,
            "min_option_class_n": args.min_option_class_n,
        },
        "cells": cells,
        "state_split_leaks": split_leaks,
        "option_mapping_counts": mapping_summary,
        "factor_diagnostics": factor_diagnostics,
        "identification_passed": bool(cells) and not split_leaks and all(
            cell["identification_passed"] for cell in cells.values()
        ),
        "passed": bool(cells) and not split_leaks and all(cell["passed"] for cell in cells.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
