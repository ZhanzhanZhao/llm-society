from __future__ import annotations

import argparse
import json
from typing import Any, Dict

import numpy as np

from collect_dataset import has_altruistic_option, sha1_str, sample_setting


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate random Schelling settings for intervention sweeps (write JSONL)."
    )
    ap.add_argument("--out_jsonl", type=str, required=True, help="Output JSONL path.")
    ap.add_argument("--n_settings", type=int, default=2000, help="Number of settings to sample.")
    ap.add_argument("--seed", type=int, default=1234, help="Random seed.")

    ap.add_argument("--H", type=int, default=20, help="Block capacity.")
    ap.add_argument(
        "--total_pop",
        type=int,
        default=-1,
        help="Total population. If -1, use default H*9/2 (matches collect_dataset.py).",
    )
    ap.add_argument("--digits", type=int, default=3, help="Prompt formatting digits.")

    ap.add_argument(
        "--allow_stay",
        action="store_true",
        default=True,
        help="Whether 'stay' is allowed in the prompt.",
    )
    ap.add_argument(
        "--no_allow_stay",
        action="store_false",
        dest="allow_stay",
        help="Disable stay option in the prompt.",
    )

    ap.add_argument(
        "--allow_overfull",
        action="store_true",
        default=False,
        help="Whether to allow occ[i] >= H (which makes some moves illegal).",
    )
    ap.add_argument(
        "--no_allow_overfull",
        action="store_false",
        dest="allow_overfull",
        help="Do not allow occ[i] >= H.",
    )

    ap.add_argument(
        "--init_var",
        type=float,
        default=None,
        help=(
            "Control snapshot imbalance (passed to init_city_occ). "
            "init_var < 0: random balls-in-bins; "
            "init_var = 0: perfectly uniform density; "
            "init_var > 0: normal noise with std = init_var * rho0 "
            "(e.g. 0.7 means 70%% of rho0). "
            "If omitted, use legacy Dirichlet+Multinomial sampling."
        ),
    )

    ap.add_argument(
        "--require_altruistic_option",
        action="store_true",
        default=False,
        help=(
            "Only keep snapshots where at least one legal move has "
            "dSelf < 0 and dCollective > 0 (altruistic sacrifice option)."
        ),
    )

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    H = int(args.H)
    total_pop = int(args.total_pop) if args.total_pop > 0 else int(H * 9 / 2)

    rng = np.random.default_rng(int(args.seed))

    out_path = args.out_jsonl
    n_written = 0
    n_sampled = 0
    with open(out_path, "w", encoding="utf-8") as f:
        while n_written < int(args.n_settings):
            try:
                occ, current_block = sample_setting(
                    H=H,
                    total_pop=total_pop,
                    rng=rng,
                    allow_overfull=bool(args.allow_overfull),
                    init_var=args.init_var,
                )
            except Exception:
                continue

            n_sampled += 1
            if args.require_altruistic_option and not has_altruistic_option(
                occ, H, current_block
            ):
                continue

            setting_blob: Dict[str, Any] = {
                "occ": occ.tolist(),
                "H": int(H),
                "current_block": int(current_block),
                "digits": int(args.digits),
                "allow_stay": bool(args.allow_stay),
            }
            setting_id = sha1_str(json.dumps(setting_blob, sort_keys=True))

            rec: Dict[str, Any] = {
                "setting_id": setting_id,
                "occ": occ.tolist(),
                "H": int(H),
                "current_block": int(current_block),
                "digits": int(args.digits),
                "allow_stay": bool(args.allow_stay),
                "allow_overfull": bool(args.allow_overfull),
                "total_pop": int(total_pop),
            }
            if args.init_var is not None:
                rec["init_var"] = float(args.init_var)
            if args.require_altruistic_option:
                rec["require_altruistic_option"] = True

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

            if n_written % 100 == 0:
                print(f"[Progress] n_written={n_written} -> {out_path}")

    accept_rate = n_written / n_sampled if n_sampled else 0.0
    print(f"[Done] wrote {n_written} settings -> {out_path}")
    if args.require_altruistic_option:
        print(
            f"[Filter] require_altruistic_option: sampled={n_sampled}, "
            f"accepted={n_written}, accept_rate={accept_rate:.3f}"
        )


if __name__ == "__main__":
    main()

