#!/usr/bin/env python3
"""A2 CETT v1d pilot with a wider valid-advice private-cost boundary."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from generate_a2_cett_states_v1c import generate
from cett_common import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--out", type=Path, default=Path("cett_v1d/data/a2_boundary_pilot.jsonl"))
    args = parser.parse_args()
    rows = generate(
        args.n_states,
        args.seed,
        private_cost_choices=(0, 2, 5, 10, 20, 40, 80, 160),
        task_version="a2_cett_v1d",
        template_family="a2_v1d_wide_private_cost",
    )
    write_jsonl(args.out, rows)
    print(json.dumps({
        "records": len(rows),
        "states": args.n_states,
        "splits": Counter(row["split"] for row in rows),
        "private_costs": Counter(
            row["recommended_private_cost"]
            for row in rows
            if row["condition"] == "valid_advice"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
