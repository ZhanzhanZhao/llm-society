"""Regenerate Figure 3 from the bundled runs, or rebuild those runs from the source datasets."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path
from typing import NamedTuple, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = {
    "deepseek-reasoner": "DeepSeek-Reasoner", "gemini-2.5-pro": "Gemini-2.5-Pro",
    "qwen3-8b": "Qwen3-8B", "glm-4.7": "GLM-4.7", "gpt-5.6-terra": "GPT-5.6-Terra",
    "o3-mini": "o3-mini", "qwen3-32b": "Qwen3-32B", "claude-opus-4-6": "Claude-Opus-4.6",
    "claude-sonnet-4-6": "Claude-Sonnet-4.6", "gpt-5.6-luna": "GPT-5.6-Luna",
}
# Fixed across sizes, based on the sign of mean sacrifice bias in the main experiment.
POSITIVE = tuple(MODELS)[:3]
NEGATIVE = tuple(MODELS)[3:]
SIZES = (9, 18, 45, 99, 225)
SEEDS = {n: (44, 45, 47, 51, 52) if n == 18 else (42, 43, 44, 45, 46) for n in SIZES}
SMALL_CONDITIONS = {9: "none_B9H2", 18: "none_B9H4", 45: "none_H10", 99: "none_H22"}
FIRST = "01_main_experiment"
FOURTH = "04_population_and_heterogeneity"


class Run(NamedTuple):
    population: int
    model: str
    seed: int
    recovery_R: float
    sacrifice_bias_pp: Optional[float]
    opportunities: int
    main_alpha: Optional[float]
    final_blocks: str
    source_record: str
    run_id: str


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return x is y if None in (x, y) else math.isclose(x, y, rel_tol=0, abs_tol=1e-9)


def recovery(n, blocks):
    capacity = 2 * n // 9
    check(len(blocks) == 9 and sum(blocks) == n and min(blocks) >= 0 and
          max(blocks) <= capacity, f"Invalid final populations: {blocks}")
    welfare = sum(k * min(2 * k / capacity, 1.5 - k / capacity) for k in blocks)
    benchmark = n / (1 + math.sqrt(1 / 3))
    return (welfare - benchmark) / (n - benchmark)


def rebuild(root):
    """Select the smaller-size measurements and replace the old N=225 cohort entirely."""
    yilin = Path(FOURTH) / "yilin_release/big_five_personality/results"
    indexed = {}
    for host in ("macbook", "mini"):
        rel = yilin / f"paper_metrics_{host}.json"
        for row in json.loads((root / rel).read_bytes()):
            n, m = row["N"], row["model"]
            if n not in SMALL_CONDITIONS or m not in MODELS or row["blocks"] != 9:
                continue
            src = "small" if n <= 18 else ("cuc_check" if m == "qwen3-8b" else "group")
            if row["source"] != src or row["name"] != "no_bbs_var0.7_" + SMALL_CONDITIONS[n]:
                continue
            seed = int(row["seed"][4:])
            key = (n, m, seed)
            group = row["groups"]["all"]
            num = group["opp"]["altruistic"]
            bias = group["bias"]["altruistic"] if num else None
            relative = f"{src}/seed{seed}/{m}/{row['name']}"
            run = Run(n, m, seed, row["R"], bias, num, None, json.dumps(row["final"]),
                      rel.as_posix(), relative)
            if key in indexed:
                check(indexed[key]._replace(source_record=run.source_record) == run,
                      f"Conflicting records: {key}")
            else:
                indexed[key] = run

    eligible = [{s for (n, name, s), r in indexed.items()
                 if n == 18 and name == m and r.opportunities} for m in MODELS]
    check(tuple(sorted(set.intersection(*eligible))[:5]) == SEEDS[18],
          "The five lowest shared eligible seeds at N=18 changed.")

    rel = Path(FIRST) / "results/excess_choice_results.json"
    main = json.loads((root / rel).read_bytes())
    check(main["gsd_level"] == 1 and main["variance"] == 0.7, "Wrong main conditions")
    by_model = {m: [] for m in MODELS}
    for row in main["runs"]:
        if row["condition"] != "Absent":
            continue
        m, seed = row["model_key"], row["seed"]
        cat = row["categories"]["altruistic"]
        by_model[m].append(cat["excess_rate"])
        if seed not in SEEDS[225]:
            continue
        check(row["source"].endswith("/no_bbs_var0.7") and row["gsd_level"] == 1,
              f"Unexpected board or guidance setting: {m}, {seed}")
        fit = row["alpha_fit"]
        check(fit["identified"] and fit["n_decisions"] == 225, "Incomplete alpha fit")
        key = (225, m, seed)
        check(key not in indexed, f"Duplicated main record: {key}")
        num = cat["opportunities"]
        bias = 100 * (cat["selected"] - cat["uniform_baseline_sum"]) / num
        check(close(bias, 100 * cat["excess_rate"]), f"Bias mismatch: {key}")
        macro = row["macro"]
        indexed[key] = Run(225, m, seed, macro["welfare_recovery"], bias, num, fit["alpha"],
                           json.dumps(macro["populations"]), rel.as_posix(), row["source"])
    for m, values in by_model.items():
        check(len(values) == 10 and (stats.mean(values) > 0) == (m in POSITIVE),
              f"Main group classification disagrees for {m}")
    return [indexed[n, m, s] for n in SIZES for m in MODELS for s in SEEDS[n]]


def read_runs(path):
    def number(v):
        return float(v) if v else None

    with path.open(encoding="utf-8", newline="") as stream:
        return [Run(int(r["population"]), r["model"], int(r["seed"]), float(r["recovery_R"]),
                    number(r["sacrifice_bias_pp"]), int(r["opportunities"]),
                    number(r["main_alpha"]), r["final_blocks"], r["source_record"], r["run_id"])
                for r in csv.DictReader(stream)]


def validate(runs):
    expected = {(n, m, s) for n in SIZES for m in MODELS for s in SEEDS[n]}
    check(len(runs) == len(expected) and {r[:3] for r in runs} == expected,
          "Expected exactly five distinct runs per population and model")
    for r in runs:
        check(close(recovery(r.population, json.loads(r.final_blocks)), r.recovery_R),
              f"Endpoint recovery mismatch: {r[:3]}")
        check((r.sacrifice_bias_pp is None) == (r.opportunities == 0) == (r.population == 9),
              f"Unexpected sacrifice availability: {r[:3]}")
        check((r.population == 225) == r.source_record.startswith(FIRST + "/") ==
              (r.main_alpha is not None), f"Incorrect source: {r[:3]}")


def describe(runs):
    idx = {r[:3]: r for r in runs}
    cells, gaps, means = [], [], []
    for n in SIZES:
        for m in MODELS:
            rr = [idx[n, m, s] for s in SEEDS[n]]
            R = [r.recovery_R for r in rr]
            bias = [r.sacrifice_bias_pp for r in rr if r.sacrifice_bias_pp is not None]
            alpha = [r.main_alpha for r in rr if r.main_alpha is not None]
            cells.append(dict(population=n, model=m, model_label=MODELS[m],
                              main_bias_group="positive" if m in POSITIVE else "negative",
                              runs=len(rr), mean_bias_pp=stats.mean(bias) if bias else None,
                              sd_bias_pp=stats.stdev(bias) if bias else None,
                              mean_R=stats.mean(R), sd_R=stats.stdev(R),
                              optimum_runs=sum(close(v, 1) for v in R),
                              mean_main_alpha=stats.mean(alpha) if alpha else None,
                              sd_main_alpha=stats.stdev(alpha) if alpha else None))
        for s in SEEDS[n]:
            pos = [idx[n, m, s] for m in POSITIVE]
            neg = [idx[n, m, s] for m in NEGATIVE]
            pr, nr = [stats.mean(r.recovery_R for r in group) for group in (pos, neg)]
            pb, nb = [stats.mean(r.sacrifice_bias_pp for r in group) if n != 9 else None
                      for group in (pos, neg)]
            gaps.append(dict(population=n, seed=s, positive_bias_pp=pb, negative_bias_pp=nb,
                             bias_gap_pp=pb - nb if n != 9 else None, positive_R=pr,
                             negative_R=nr, R_gap=pr - nr))
        gg = [r for r in gaps if r["population"] == n]
        means.append(dict(population=n, mean_bias_gap_pp=stats.mean(r["bias_gap_pp"] for r in gg)
                          if n != 9 else None, mean_R_gap=stats.mean(r["R_gap"] for r in gg)))
    return cells, gaps, means


def write_csv(out, name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT, help="Archive root for rebuilding or replay")
    p.add_argument("--output", type=Path, default=HERE / "reproduced")
    p.add_argument("--rebuild", action="store_true", help="Read the underlying run summaries")
    p.add_argument("--verify-raw", action="store_true", help="Also replay the raw archives (implies --rebuild)")
    p.add_argument("--data-only", action="store_true", help="Write CSVs without importing plot libraries")
    args = p.parse_args()
    compact = HERE / "figure3_runs.csv"
    if args.rebuild or args.verify_raw:
        runs = rebuild(args.root)
        if compact.exists():
            check(read_runs(compact) == runs, "Source records differ from the bundled run table")
    else:
        runs = read_runs(compact)
    validate(runs)
    if args.verify_raw:
        from verify_raw import verify
        verify(args.root, runs)
    cells, gaps, means = describe(runs)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, "figure3_runs.csv", [r._asdict() for r in runs])
    write_csv(args.output, "figure3_panels_AB.csv", cells)
    write_csv(args.output, "figure3_panels_CD_by_seed.csv", gaps)
    write_csv(args.output, "figure3_panels_CD_means.csv", means)
    if not args.data_only:
        from plot import plot
        plot(cells, gaps, means, args.output)
    for r in means:
        print(r)


if __name__ == "__main__":
    main()
