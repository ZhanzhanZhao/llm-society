"""Rebuild Figure 4 and its cell summaries from the released run-level data."""
import argparse
import csv
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
LEVELS = {
    "gpt-5.6-terra": "A55", "gpt-5.6-luna": "A6", "glm-4.7": "A55",
    "claude-sonnet-4-6": "A55", "qwen3-32b": "O6", "o3-mini": "A6",
    "claude-opus-4-6": "A6",
}
SHARES = {"A": (0, 20, 40, 60, 80, 100), "B": (20, 40, 60, 80), "C": (20, 40, 60, 80)}
MAIN = Path("01_main_experiment/data/runs.zip")
METRICS = Path("04_population_and_heterogeneity/yilin_release/big_five_personality/results")


def cells():
    for panel, shares in SHARES.items():
        for model in LEVELS:
            for share in shares:
                yield panel, model, share


def specification(panel, model, share):
    if panel == "A":
        if share == 0:
            return model, "no_bbs_var0.7"
        condition = LEVELS[model] + "_text" + (f"_p{share}" if share < 100 else "")
        return model, "no_bbs_var0.7_" + condition
    return ("mix__" + model + "__gemini-2.5-pro",
            f"no_bbs_var0.7_alt{share}" + ("_id" if panel == "C" else ""))


def recovery(counts):
    if (len(counts) != 9 or sum(counts) != 225 or
            any(type(n) is not int or not 0 <= n <= 50 for n in counts)):
        raise ValueError(f"Invalid final block populations: {counts}")
    # Sum in exact units of 1/50 to avoid block-order rounding differences.
    utility = sum(n * min(2 * n, 75 - n) for n in counts) / 50
    selfish = 1 / (1 + math.sqrt(1 / 3))
    return (utility / 225 - selfish) / (1 - selfish)


def main_endpoint(archive, model, seed):
    """Count the 225 residents at the main experiment's recorded endpoint."""
    prefix = f"Data/gsd1_experiment_runs/seed{seed}/{model}/no_bbs_var0.7/"
    state = json.loads(archive.read(prefix + "simulation_state.json"))
    step = state["convergence_step"]
    if step is None or step < 0:
        step = state["last_completed_step"]
    counts = [0] * 9
    for i in range(225):
        path = prefix + f"trajectories/R{i}.json"
        history = json.loads(archive.read(path))["migration_history"]
        action, = (h for h in history if int(h["step"]) == step)
        destination = int(action["to_block"])
        if destination not in range(9):
            raise ValueError(f"Invalid block in {path}")
        counts[destination] += 1
    return counts, step + 1, MAIN.as_posix() + "#" + prefix


def archive_rows(root):
    # Match the merge order of yilin_release/big_five_personality/paper_tables.py.
    metrics = {}
    for host in ("mini", "macbook"):
        path = METRICS / f"paper_metrics_{host}.json"
        for i, item in enumerate(json.loads((root / path).read_text(encoding="utf-8"))):
            if item["source"] == "group":
                key = item["model"], item["name"], item["seed"]
                metrics[key] = item, f"{path.as_posix()}#{i}"
    with zipfile.ZipFile(root / MAIN) as archive:
        for panel, model, share in cells():
            run_model, condition = specification(panel, model, share)
            for seed in SEEDS:
                if panel == "A" and share == 0:
                    counts, endpoint, source = main_endpoint(archive, model, seed)
                else:
                    item, source = metrics[run_model, condition, f"seed{seed}"]
                    if (item["N"], item["blocks"], item["cap"]) != (225, 9, 50):
                        raise ValueError(f"Wrong city layout in {source}")
                    counts, endpoint = item["final"], ""
                    if abs(recovery(counts) - item["R"]) > 1e-10:
                        raise ValueError(f"Recovery differs from archived value in {source}")
                yield dict(panel=panel, model=model, share=share, seed=seed, run_model=run_model,
                           condition=condition, endpoint_round=endpoint, populations=json.dumps(counts),
                           R=recovery(counts), optimal=int(counts == [25] * 9), source=source)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["panel"], row["model"], int(row["share"])
        seed = int(row["seed"])
        if seed in groups[key] or (row["run_model"], row["condition"]) != specification(*key):
            raise ValueError(f"Duplicate or incorrect treatment at {key}, seed {seed}")
        counts = json.loads(row["populations"])
        value = recovery(counts)
        if not math.isclose(value, float(row["R"]), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"Unexpected recovery at {key}, seed {seed}")
        if int(row["optimal"]) != int(counts == [25] * 9):
            raise ValueError(f"Unexpected success indicator at {key}, seed {seed}")
        groups[key][seed] = value
    if set(groups) != set(cells()):
        raise ValueError("Expected 42 panel A cells and 28 cells each in B and C")
    summaries = []
    for key in cells():
        panel, model, share = key
        if set(groups[key]) != set(SEEDS):
            raise ValueError(f"Incorrect seed selection for {key}")
        values = list(groups[key].values())
        summaries.append(dict(panel=panel, model=model, share=share,
                              condition=specification(*key)[1], runs=len(values),
                              R_mean=mean(values), R_sd=round(math.sqrt(variance(values)), 12), optimal=values.count(1.0)))
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "reproduced",
                   help="Output directory for both CSV files and the plotted figure.")
    p.add_argument("--from-archive", action="store_true",
                   help="Recompute run endpoints from the larger source archive.")
    p.add_argument("--root", type=Path, default=HERE.parent.parent.parent,
                   help="Directory containing 01_main_experiment and 04_population_and_heterogeneity.")
    p.add_argument("--data-only", action="store_true", help="Skip plotting. Requires only Python.")
    args = p.parse_args()
    records = (list(archive_rows(args.root)) if args.from_archive
               else read_csv(HERE / "figure4_runs.csv"))
    summaries = summarize(records)
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out / "figure4_runs.csv", records)
    save_csv(args.out / "figure4_cells.csv", summaries)
    if not args.data_only:
        from plot_figure4 import plot
        plot(summaries, args.out)
    print(f"Figure 4: {len(records)} runs, {len(summaries)} cells, seeds {SEEDS}.")
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
