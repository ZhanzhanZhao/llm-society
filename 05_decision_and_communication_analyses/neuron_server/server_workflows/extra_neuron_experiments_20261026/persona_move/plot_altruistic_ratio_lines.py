from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import math
from collections import defaultdict
from typing import DefaultDict, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read_alpha_ratio_from_csv(path: str) -> List[Tuple[float, float]]:
    """
    Expected columns:
      - alpha
      - altruistic_ratio (or legacy typo: altruitic_ratio)
    """
    pairs: List[Tuple[float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"[{path}] empty csv (no header)")

        fieldnames = [h.strip() for h in reader.fieldnames if h is not None]
        alpha_key = None
        ratio_key = None
        for k in fieldnames:
            lk = k.lower()
            if lk == "alpha":
                alpha_key = k
            if lk in ("altruistic_ratio", "altruitic_ratio"):
                ratio_key = k

        if alpha_key is None or ratio_key is None:
            raise RuntimeError(
                f"[{path}] missing required columns. Need alpha + altruistic_ratio. "
                f"Got columns={fieldnames}"
            )

        for row in reader:
            if row is None:
                continue
            a_raw = row.get(alpha_key)
            r_raw = row.get(ratio_key)
            if a_raw is None or r_raw is None:
                continue
            a_raw = a_raw.strip()
            r_raw = r_raw.strip()
            if not a_raw or not r_raw:
                continue
            try:
                a = float(a_raw)
                r = float(r_raw)
            except Exception:
                continue
            # Skip NaN/inf silently.
            if r != r:  # NaN check
                continue
            pairs.append((a, r))

    pairs.sort(key=lambda x: x[0])
    return pairs


def _read_alpha_list_from_csv(path: str) -> List[float]:
    alphas: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        alpha_key: Optional[str] = None
        for k in reader.fieldnames:
            if k is not None and k.strip().lower() == "alpha":
                alpha_key = k
                break
        if alpha_key is None:
            raise RuntimeError(f"[{path}] missing alpha column")
        for row in reader:
            a_raw = row.get(alpha_key)
            if a_raw is None:
                continue
            a_raw = str(a_raw).strip()
            if not a_raw:
                continue
            try:
                alphas.append(float(a_raw))
            except Exception:
                continue
    # Keep order stable but drop duplicates.
    seen = set()
    uniq: List[float] = []
    for a in alphas:
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return sorted(uniq)


def _read_samples_per_setting_from_csv(path: str) -> Optional[int]:
    """
    Try to infer `samples_per_setting` from a pooled CSV file.
    If inconsistent across rows, we still return the first non-null value.
    """
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return None

        spp_key: Optional[str] = None
        for k in reader.fieldnames:
            if k is not None and k.strip().lower() == "samples_per_setting":
                spp_key = k
                break
        if spp_key is None:
            return None

        for row in reader:
            raw = row.get(spp_key)
            if raw is None:
                continue
            raw = str(raw).strip()
            if not raw:
                continue
            try:
                return int(float(raw))
            except Exception:
                continue
    return None


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _compute_setting_level_ci(
    *,
    answers_jsonl_path: str,
    alphas_allowed: Optional[List[float]],
    samples_per_setting: int,
    strict_valid_count: bool,
) -> Tuple[List[float], List[float], List[float], List[float], List[int]]:
    """
    Setting-level stats:
    - Group by (alpha, setting_id)
    - For each setting, compute ratio = altruistic_sacrifice_count / samples_per_setting
      where altruistic_sacrifice is the jsonl field `sat` among status == "valid".
    - For each alpha, compute mean and 95% CI over setting-level ratios.
    """
    allowed_set = set(alphas_allowed) if alphas_allowed is not None else None

    # (alpha, setting_id) -> counts
    per_setting: DefaultDict[Tuple[float, str], Dict[str, int]] = defaultdict(
        lambda: {"valid": 0, "altru": 0}
    )

    with open(answers_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)

            alpha_raw = obj.get("alpha")
            if alpha_raw is None:
                continue
            try:
                alpha = float(alpha_raw)
            except Exception:
                continue
            if allowed_set is not None and alpha not in allowed_set:
                continue

            status = obj.get("status")
            if status != "valid":
                continue

            sid = obj.get("setting_id")
            if sid is None:
                continue
            sid = str(sid)

            sat = obj.get("sat")
            # In this dataset, valid rows should have sat as bool, but be defensive.
            if sat is None:
                continue
            is_altruistic_sacrifice = bool(sat)

            st = per_setting[(alpha, sid)]
            st["valid"] += 1
            st["altru"] += int(is_altruistic_sacrifice)

    # Aggregate per alpha in csv alpha order (if provided).
    alpha_order = sorted(allowed_set) if allowed_set is not None else sorted({k[0] for k in per_setting})

    xs: List[float] = []
    means: List[float] = []
    lowers: List[float] = []
    uppers: List[float] = []
    n_settings_used: List[int] = []

    skipped_by_alpha: DefaultDict[float, int] = defaultdict(int)
    used_by_alpha: DefaultDict[float, int] = defaultdict(int)

    for alpha in alpha_order:
        ratios: List[float] = []
        for (a, _sid), st in per_setting.items():
            if a != alpha:
                continue

            valid_cnt = st["valid"]
            altru_cnt = st["altru"]
            if strict_valid_count and valid_cnt != samples_per_setting:
                skipped_by_alpha[alpha] += 1
                continue
            if valid_cnt <= 0:
                continue

            # In strict mode, valid_cnt == samples_per_setting so this is the setting-level ratio
            # as requested (only taking values in {0,0.2,...,1.0} when spp=5).
            if strict_valid_count:
                ratio = float(altru_cnt) / float(samples_per_setting)
            else:
                ratio = float(altru_cnt) / float(valid_cnt)
            ratios.append(ratio)

        if not ratios:
            continue

        n = len(ratios)
        mean = sum(ratios) / float(n)

        if n > 1:
            var = sum((r - mean) ** 2 for r in ratios) / float(n - 1)  # sample variance (ddof=1)
            std = math.sqrt(var)
        else:
            std = 0.0

        se = std / math.sqrt(float(n)) if n > 0 else float("nan")
        ci_delta = 1.96 * se
        lower = _clamp01(mean - ci_delta)
        upper = _clamp01(mean + ci_delta)

        xs.append(alpha)
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
        n_settings_used.append(n)
        used_by_alpha[alpha] += n

    # Print a compact diagnostic to help validate that we really used ~1000 settings/alpha.
    for alpha in xs:
        skipped = skipped_by_alpha.get(alpha, 0)
        used = used_by_alpha.get(alpha, 0)
        if skipped > 0:
            print(f"[CI] alpha={alpha:g}: used_settings={used}, skipped_incomplete={skipped}")
        else:
            print(f"[CI] alpha={alpha:g}: used_settings={used}")

    return xs, means, lowers, uppers, n_settings_used


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot altruistic_ratio vs alpha as line chart.")
    ap.add_argument(
        "--csv_paths",
        type=str,
        nargs="+",
        required=True,
        help="One or more CSV paths. Supports glob patterns like results/*.csv.",
    )
    ap.add_argument(
        "--labels",
        type=str,
        nargs="*",
        default=None,
        help="Optional labels for each CSV (same length as csv_paths after glob expansion).",
    )
    ap.add_argument("--output", type=str, default="altruistic_ratio_lines.png", help="Output PNG path.")
    ap.add_argument("--title", type=str, default=None, help="Plot title.")
    ap.add_argument("--xlabel", type=str, default="alpha")
    ap.add_argument("--ylabel", type=str, default="altruistic_ratio")
    ap.add_argument("--show_points", action="store_true", default=False, help="Draw markers on points.")
    ap.add_argument(
        "--answers_jsonl",
        type=str,
        default=None,
        help="If provided, switch to setting-level aggregation using `status==valid` and `sat`.",
    )
    ap.add_argument(
        "--samples_per_setting",
        type=int,
        default=None,
        help="Used by setting-level aggregation. If not provided, inferred from --csv_paths[0].",
    )
    ap.add_argument(
        "--no_strict_valid_count",
        action="store_false",
        dest="strict_valid_count",
        default=True,
        help="If set, allow settings with != samples_per_setting valid samples (not recommended for this figure).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    expanded: List[str] = []
    for p in args.csv_paths:
        if any(ch in p for ch in ["*", "?", "["]):
            expanded.extend(sorted(glob.glob(p)))
        else:
            expanded.append(p)

    # Deduplicate while preserving order.
    seen = set()
    csv_list: List[str] = []
    for p in expanded:
        if p not in seen:
            seen.add(p)
            csv_list.append(p)

    if not csv_list:
        raise RuntimeError("No CSV files matched/loaded.")

    if args.labels is not None:
        if len(args.labels) != len(csv_list):
            raise RuntimeError(
                f"--labels length mismatch: got {len(args.labels)} labels but {len(csv_list)} csv files."
            )
        labels = list(args.labels)
    else:
        labels = [os.path.splitext(os.path.basename(p))[0] for p in csv_list]

    # Setting-level CI mode (preferred for paper/internal draft).
    if args.answers_jsonl is not None:
        if len(csv_list) < 1:
            raise RuntimeError("--csv_paths must have at least one file when using --answers_jsonl")

        inferred_spp = _read_samples_per_setting_from_csv(csv_list[0])
        samples_per_setting = args.samples_per_setting if args.samples_per_setting is not None else inferred_spp
        if samples_per_setting is None:
            raise RuntimeError(
                "Cannot infer `samples_per_setting` from CSV. Please pass --samples_per_setting explicitly."
            )

        alpha_order = _read_alpha_list_from_csv(csv_list[0])
        xs, means, lowers, uppers, n_settings_used = _compute_setting_level_ci(
            answers_jsonl_path=args.answers_jsonl,
            alphas_allowed=alpha_order,
            samples_per_setting=samples_per_setting,
            strict_valid_count=bool(args.strict_valid_count),
        )

        # Recommended titles/labels unless user overrides via non-default values.
        default_title = "Effect of activation scaling on altruistic-sacrifice rate"
        default_xlabel = r"Activation scaling factor $\alpha$"
        default_ylabel = "Altruistic-sacrifice rate"
        title = args.title if args.title is not None else default_title
        xlabel = args.xlabel if args.xlabel != "alpha" else default_xlabel
        ylabel = args.ylabel if args.ylabel != "altruistic_ratio" else default_ylabel

        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        ax.plot(xs, means, linewidth=2.0, marker="o" if args.show_points else None, label=None)
        ax.fill_between(xs, lowers, uppers, color="C0", alpha=0.12)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25, linewidth=0.8)

        # Add a small y margin based on CI range.
        y_min = min(lowers)
        y_max = max(uppers)
        if y_max - y_min < 1e-9:
            margin = 0.05
        else:
            margin = 0.06 * (y_max - y_min)
        ax.set_ylim(max(0.0, y_min - margin), min(1.0, y_max + margin))

        fig.tight_layout()

        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(args.output, dpi=200)
        print(f"[Done] saved -> {args.output}")
        return

    # Legacy pooled-only mode (one or multiple CSV lines).
    plt.figure(figsize=(9, 5))
    for path, label in zip(csv_list, labels):
        pairs = _read_alpha_ratio_from_csv(path)
        if not pairs:
            print(f"[Warn] No valid points in {path}, skipping.")
            continue
        xs = [a for a, _ in pairs]
        ys = [r for _, r in pairs]
        if args.show_points:
            plt.plot(xs, ys, marker="o", linewidth=2, label=label)
        else:
            plt.plot(xs, ys, linewidth=2, label=label)

    plt.xlabel(args.xlabel)
    plt.ylabel(args.ylabel)
    if args.title:
        plt.title(args.title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.savefig(args.output, dpi=200)
    print(f"[Done] saved -> {args.output}")


if __name__ == "__main__":
    main()

