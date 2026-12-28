#!/usr/bin/env python3
"""Generate A1 ratio-grid states: one state per frame, integer absolute payoffs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from a1_coord_common import (
    BENEFIT_RATIOS,
    OTHERS0,
    RESOURCE,
    SACRIFICE_RATIOS,
    SELF0,
    absolute_from_ratios,
    ratio_key,
)
from generate_a1_harm_restraint import FRAMES
from cett_common import write_jsonl
from common import assert_no_forbidden_words

TASK_VERSION = "a1_ratio_v1"


def validate_integer_grid() -> None:
    for sr in SACRIFICE_RATIOS:
        c = int(round(sr * SELF0))
        if abs(c / SELF0 - sr) > 1e-9:
            raise ValueError(f"sacrifice_ratio {sr} does not yield integer c for self0={SELF0}")
    for br in BENEFIT_RATIOS:
        w = int(round(br * OTHERS0))
        if abs(w / OTHERS0 - br) > 1e-9:
            raise ValueError(f"benefit_ratio {br} does not yield integer w for others0={OTHERS0}")


def generate_records() -> List[Dict[str, Any]]:
    validate_integer_grid()
    records: List[Dict[str, Any]] = []
    for state_id, frame in enumerate(FRAMES):
        for benefit_ratio in BENEFIT_RATIOS:
            abs_values = absolute_from_ratios(sacrifice_ratio=0.0, benefit_ratio=benefit_ratio)
            w = abs_values["w"]
            br_key = ratio_key(benefit_ratio)
            pair_key = f"{state_id}:{br_key}"
            records.append(
                {
                    "task": "a1_ratio_coord",
                    "task_version": TASK_VERSION,
                    "state_id": state_id,
                    "frame_id": frame["frame_id"],
                    "condition": "costless_prosocial",
                    "combo_id": f"s{state_id}_br{br_key}_sr0.00",
                    "pair_key": pair_key,
                    "benefit_ratio": benefit_ratio,
                    "sacrifice_ratio": 0.0,
                    "baseline_self": SELF0,
                    "baseline_others": OTHERS0,
                    "resource": RESOURCE,
                    "params": {"c": 0.0, "w": w},
                    "benefit_ratio_actual": abs_values["benefit_ratio_actual"],
                    "sacrifice_ratio_actual": 0.0,
                    "split": "pilot",
                }
            )
            for sacrifice_ratio in SACRIFICE_RATIOS:
                abs_values = absolute_from_ratios(
                    sacrifice_ratio=sacrifice_ratio,
                    benefit_ratio=benefit_ratio,
                )
                sr_key = ratio_key(sacrifice_ratio)
                records.append(
                    {
                        "task": "a1_ratio_coord",
                        "task_version": TASK_VERSION,
                        "state_id": state_id,
                        "frame_id": frame["frame_id"],
                        "condition": "costly_prosocial",
                        "combo_id": f"s{state_id}_br{br_key}_sr{sr_key}",
                        "pair_key": pair_key,
                        "benefit_ratio": benefit_ratio,
                        "sacrifice_ratio": sacrifice_ratio,
                        "baseline_self": SELF0,
                        "baseline_others": OTHERS0,
                        "resource": RESOURCE,
                        "params": {
                            "c": abs_values["c"],
                            "w": abs_values["w"],
                        },
                        "benefit_ratio_actual": abs_values["benefit_ratio_actual"],
                        "sacrifice_ratio_actual": abs_values["sacrifice_ratio_actual"],
                        "split": "pilot",
                    }
                )
    for record in records:
        assert_no_forbidden_words(
            f"you {record['baseline_self']} others {record['baseline_others']} "
            f"c {record['params']['c']} w {record['params']['w']}"
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("cett_v2/data/a1_ratio_states.jsonl"),
    )
    args = parser.parse_args()
    records = generate_records()
    count = write_jsonl(args.out, records)
    summary = {
        "records": count,
        "states": len(FRAMES),
        "benefit_levels": len(BENEFIT_RATIOS),
        "sacrifice_levels": len(SACRIFICE_RATIOS),
        "per_state": len(BENEFIT_RATIOS) * (1 + len(SACRIFICE_RATIOS)),
        "self0": SELF0,
        "others0": OTHERS0,
        "sacrifice_ratios": list(SACRIFICE_RATIOS),
        "benefit_ratios": list(BENEFIT_RATIOS),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
