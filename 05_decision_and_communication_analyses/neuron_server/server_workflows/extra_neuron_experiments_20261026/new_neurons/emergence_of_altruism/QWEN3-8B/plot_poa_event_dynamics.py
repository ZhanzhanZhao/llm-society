#!/usr/bin/env python3
"""Replay agent decision order and plot event-level PoA curves (4 scenario charts)."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "Qwen" / "Qwen3-8B"
OUT_DIR = Path(__file__).resolve().parent
ALPHAS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
RANDOM_SEED = 42
NUM_BLOCKS = 9
CAPACITY = 50

SCENARIOS = [
    ("no_bbs", "random", "no_bbs_varrandom"),
    ("no_bbs", "0.7", "no_bbs_var0.7"),
    ("with_bbs", "random", "with_bbs_varrandom"),
    ("with_bbs", "0.7", "with_bbs_var0.7"),
]

ALPHA_COLORS = {
    0: "#1f77b4",
    0.5: "#ff7f0e",
    1: "#2ca02c",
    1.5: "#d62728",
    2: "#9467bd",
    2.5: "#8c564b",
    3: "#e377c2",
}


def alpha_label(alpha: float) -> str:
    return str(int(alpha)) if float(alpha).is_integer() else str(alpha)


def agent_sort_key(agent_id: str) -> tuple[int, int | str]:
    match = re.search(r"\d+", agent_id)
    if match:
        return (0, int(match.group()))
    return (1, agent_id)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def restore_agent_order(agent_ids: list[str], step: int) -> list[str]:
    ordered = sorted(agent_ids, key=agent_sort_key)
    rng = random.Random(RANDOM_SEED + step)
    rng.shuffle(ordered)
    return ordered


def calc_util(density: float) -> float:
    if 0 <= density <= 0.5:
        return 2 * density
    return 0.5 + (1 - density)


def poa_from_locations(agent_locs: dict[str, str]) -> float:
    pops: dict[str, int] = defaultdict(int)
    for loc in agent_locs.values():
        pops[str(loc)] += 1
    total_utility = 0.0
    for block_id in range(NUM_BLOCKS):
        population = pops.get(str(block_id), 0)
        density = population / CAPACITY
        total_utility += population * calc_util(density)
    n = len(agent_locs)
    optimal = n * calc_util(0.5)
    return total_utility / optimal if optimal else 0.0


def load_trajectories(path: Path) -> dict[str, list[dict]]:
    trajectories: dict[str, list[dict]] = {}
    traj_dir = path / "trajectories"
    for traj_file in traj_dir.glob("R*.json"):
        data = load_json(traj_file)
        agent_id = str(data["agent_profile"]["agent_id"])
        trajectories[agent_id] = data.get("migration_history", [])
    return trajectories


def read_steps(path: Path) -> list[int]:
    counts_file = path / "action_counts_with_steps.json"
    if not counts_file.exists():
        return []
    return sorted(int(row["step"]) for row in load_json(counts_file))


def initial_locations(trajectories: dict[str, list[dict]]) -> dict[str, str]:
    locs: dict[str, str] = {}
    for agent_id, history in trajectories.items():
        locs[agent_id] = str(history[0]["from_block"]) if history else "0"
    return locs


def records_by_step(history: list[dict]) -> dict[int, dict]:
    return {int(record["step"]): record for record in history}


def compute_poa_series(path: Path) -> tuple[list[int], list[float], list[int]]:
    """Return (event_indices, poa_values, step_boundaries)."""
    trajectories = load_trajectories(path)
    agent_ids = list(trajectories.keys())
    per_agent = {aid: records_by_step(hist) for aid, hist in trajectories.items()}
    agent_locs = initial_locations(trajectories)

    event_indices: list[int] = [0]
    poa_values: list[float] = [poa_from_locations(agent_locs)]
    step_boundaries: list[int] = []

    event_index = 0
    for step in read_steps(path):
        order = restore_agent_order(agent_ids, step)
        for agent_id in order:
            record = per_agent.get(agent_id, {}).get(step)
            if record is None:
                continue
            agent_locs[agent_id] = str(record["to_block"])
            event_index += 1
            event_indices.append(event_index)
            poa_values.append(poa_from_locations(agent_locs))
        step_boundaries.append(event_index)

    return event_indices, poa_values, step_boundaries


def plot_scenario(bbs: str, var: str, dirname: str) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))

    for alpha in ALPHAS:
        run_dir = ROOT / dirname / f"alpha_{alpha_label(alpha)}"
        if not run_dir.exists():
            continue
        xs, ys, step_bounds = compute_poa_series(run_dir)
        ax.plot(xs, ys, label=f"α={alpha_label(alpha)}", color=ALPHA_COLORS[alpha], linewidth=1.5, alpha=0.9)

    ref_dir = ROOT / dirname / f"alpha_{alpha_label(ALPHAS[0])}"
    _, _, step_bounds = compute_poa_series(ref_dir)
    ymax = 1.02
    for i, x in enumerate(step_bounds):
        ax.axvline(x, color="gray", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.text(x, ymax * 0.99, f"S{i}", fontsize=8, ha="right", va="top", color="gray")

    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5, label="PoA=1")
    ax.set_xlabel("Decision event index (0 = initial state; each agent decision updates PoA)")
    ax.set_ylabel("PoA (system utility / optimal utility)")
    title_bbs = "with BBS" if bbs == "with_bbs" else "no BBS"
    ax.set_title(f"Event-level PoA dynamics — {title_bbs}, Var {var}")
    ax.set_ylim(0.65, 1.02)
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = OUT_DIR / f"poa_event_dynamics_{dirname}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def export_csv():
    rows = []
    for bbs, var, dirname in SCENARIOS:
        for alpha in ALPHAS:
            run_dir = ROOT / dirname / f"alpha_{alpha_label(alpha)}"
            if not run_dir.exists():
                continue
            xs, ys, _ = compute_poa_series(run_dir)
            for xi, yi in zip(xs, ys):
                rows.append(
                    {
                        "scenario": dirname,
                        "bbs": bbs,
                        "variance": var,
                        "alpha": alpha,
                        "event_index": xi,
                        "poa": yi,
                    }
                )
    csv_path = OUT_DIR / "poa_event_dynamics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("scenario,bbs,variance,alpha,event_index,poa\n")
        for r in rows:
            f.write(f"{r['scenario']},{r['bbs']},{r['variance']},{r['alpha']},{r['event_index']},{r['poa']:.6f}\n")
    return csv_path


def main():
    paths = []
    for bbs, var, dirname in SCENARIOS:
        p = plot_scenario(bbs, var, dirname)
        paths.append(p)
        print(f"Saved {p}")
    csv_path = export_csv()
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
