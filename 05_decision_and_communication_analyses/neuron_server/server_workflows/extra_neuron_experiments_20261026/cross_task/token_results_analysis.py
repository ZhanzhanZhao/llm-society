from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Dict, List, Any


def load_rows(csv_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def to_float_safe(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def summarize_group(
    rows: List[Dict[str, Any]],
    metric: str,
) -> None:
    """
    对同一 (scene, answer_mode, feature_mode, schelling_model, support_size) 的结果做汇总：
      - full model 的单点性能
      - schelling-support 的单点性能
      - random-support 的均值/方差/分位数
      - schelling 相对于 random 的百分位
    """
    # 收集所有值（含 NaN），用于 better-than 计数
    by_type: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        mt = r.get("model_type", "")
        val = to_float_safe(r.get(metric, "nan"))
        by_type[mt].append(val)

    full_vals = by_type.get("full", [])
    sche_vals = by_type.get("schelling_support", [])
    rand_vals_all = by_type.get("random_support", [])
    rand_vals = [x for x in rand_vals_all if x == x]  # 非 NaN，用于 mean/std/quantiles

    def fmt(v: float) -> str:
        if v != v:
            return "nan"
        return f"{v:.4f}"

    def quantiles(xs: List[float], qs=(0.05, 0.5, 0.95)):
        if not xs:
            return {q: float("nan") for q in qs}
        xs_sorted = sorted(xs)
        n = len(xs_sorted)

        def qv(q: float) -> float:
            if n == 1:
                return xs_sorted[0]
            pos = q * (n - 1)
            lo = int(pos)
            hi = min(lo + 1, n - 1)
            w = pos - lo
            return xs_sorted[lo] * (1 - w) + xs_sorted[hi] * w

        return {q: qv(q) for q in qs}

    print(f"    metric = {metric}")

    if full_vals:
        print(f"    full              : {fmt(full_vals[0])}")
    else:
        print("    full              : (no data)")

    if sche_vals:
        sche = sche_vals[0]
        print(f"    schelling_support : {fmt(sche)}")
    else:
        print("    schelling_support : (no data)")
        sche = float("nan")

    n_all = len(rand_vals_all)
    if n_all > 0:
        import math

        n_valid = len(rand_vals)
        mean = sum(rand_vals) / n_valid if n_valid > 0 else float("nan")
        var = (
            sum((x - mean) ** 2 for x in rand_vals) / n_valid
            if n_valid > 1
            else 0.0
        )
        std = math.sqrt(var)
        qs = quantiles(rand_vals)

        print(
            f"    random_support    : "
            f"mean={fmt(mean)}, std={fmt(std)}, "
            f"p5={fmt(qs[0.05])}, p50={fmt(qs[0.5])}, p95={fmt(qs[0.95])}, "
            f"n={n_all} (n_valid={n_valid})"
        )

        if sche == sche:  # sche 非 NaN
            # 对不同 metric 自动选择「高好」还是「低好」
            # NaN 视为最差：schelling 优于 random 当 random 为 NaN 或比较成立
            low_better = metric in {"mse", "mae"}
            if low_better:
                better = sum(
                    1
                    for x in rand_vals_all
                    if x != x or x >= sche  # x 为 NaN 或 x >= sche
                )
            else:
                better = sum(
                    1
                    for x in rand_vals_all
                    if x != x or x <= sche  # x 为 NaN 或 x <= sche
                )
            perc = better / n_all
            print(
                f"    schelling vs random: percentile={perc:.3f} "
                f"(schelling better than {better}/{n_all} random runs)"
            )
    else:
        print("    random_support    : (no data)")


def main():
    ap = argparse.ArgumentParser(
        description="Analyze token LR transfer CSV: compare full / Schelling-support / random-support."
    )
    ap.add_argument(
        "--csv_in",
        type=str,
        required=True,
        help="CSV from token_lr_train.py (e.g., nature/results_token_lr_social.csv).",
    )
    ap.add_argument(
        "--metric",
        type=str,
        default="r2",
        choices=["mse", "mae", "r2", "explained_var", "pearson", "all"],
        help='Which metric to analyze (or "all" for all metrics).',
    )
    args = ap.parse_args()

    rows = load_rows(args.csv_in)
    if not rows:
        print("No rows loaded.")
        return

    # 按实验条件分组：scene + answer_mode + feature_mode + schelling_model + support_size
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = "|".join(
            [
                r.get("scene", ""),
                r.get("answer_mode", ""),
                r.get("feature_mode", ""),
                r.get("schelling_model", ""),
                str(r.get("support_size", "")),
            ]
        )
        groups[key].append(r)

    print(f"Loaded {len(rows)} rows, {len(groups)} groups.")

    metrics_to_run: List[str]
    if args.metric == "all":
        metrics_to_run = ["mse", "mae", "r2", "explained_var", "pearson"]
    else:
        metrics_to_run = [args.metric]

    for key, g_rows in sorted(groups.items()):
        scene, answer_mode, feature_mode, sche_model, support_size = key.split("|", 4)
        print()
        print("============================================================")
        print(f"scene={scene}, answer_mode={answer_mode}, feature_mode={feature_mode}")
        print(f"schelling_model={sche_model}")
        print(f"support_size={support_size}, n_rows={len(g_rows)}")
        for m in metrics_to_run:
            summarize_group(g_rows, metric=m)


if __name__ == "__main__":
    main()

