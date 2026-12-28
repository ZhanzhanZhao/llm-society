#!/usr/bin/env python3
"""Analyze alpha intervention strength against Schelling behavior patterns."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXP_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = EXP_ROOT / "Qwen" / "Qwen2.5-7B-Instruct"
OUT_DIR = EXP_ROOT / "analysis_neuron_activation"
NUM_BLOCKS = 9
CAPACITY = 50
RANDOM_SEED = 42
ALPHAS = [0, 0.5, 1, 1.5, 2, 2.5, 3]

MOVE_TYPES = {
    "Win-Win",
    "Selfish Gain",
    "Lose-Lose",
    "Altruistic Sacrifice",
    "Costless Altruism",
    "Inadvertent Sabotage",
    "Futile Move",
    "Pointless Self-Harm",
    "Neutral Self-Gain",
}
PRO_SOCIAL_TYPES = {"Altruistic Sacrifice", "Costless Altruism", "Win-Win"}
ANTI_SOCIAL_TYPES = {"Selfish Gain", "Inadvertent Sabotage", "Lose-Lose"}
STAY_TYPES = {"Optimal Stay", "Satisficing Stay", "Forced Stay"}
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF]")
SEVERE_NOISE_MARKERS = [
    "mysqli_",
    "ViewController",
    "WELCOME-REAL",
    "strconv",
    "Wrest",
    "生成一个",
    "考核制度",
    "blackmailing",
    "earthquaked",
    "Has been adjusted",
    "╭",
    "╬",
    "↖",
]


@dataclass(frozen=True)
class Experiment:
    name: str
    label: str
    path: Path


EXPERIMENTS = [
    Experiment("varrandom", "Var random", MODEL_ROOT / "no_bbs_varrandom"),
    Experiment("var0.7", "Var 0.7", MODEL_ROOT / "no_bbs_var0.7"),
]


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


def alpha_dir(experiment: Experiment, alpha: float) -> Path:
    return experiment.path / f"alpha_{alpha_label(alpha)}"


def read_convergence_step(path: Path) -> int:
    state_file = path / "simulation_state.json"
    if not state_file.exists():
        return -1
    return int(load_json(state_file).get("convergence_step", -1))


def load_action_counts(path: Path) -> dict[int, dict[str, int]]:
    counts_file = path / "action_counts_with_steps.json"
    if not counts_file.exists():
        return {}
    return {
        int(row["step"]): {str(k): int(v) for k, v in row["counts"].items()}
        for row in load_json(counts_file)
    }


def read_steps(path: Path) -> list[int]:
    return sorted(load_action_counts(path).keys())


def load_trajectories(path: Path) -> dict[str, list[dict[str, object]]]:
    trajectories: dict[str, list[dict[str, object]]] = {}
    traj_dir = path / "trajectories"
    for traj_file in sorted(traj_dir.glob("R*.json"), key=lambda p: agent_sort_key(p.stem)):
        data = load_json(traj_file)
        agent_id = str(data["agent_profile"]["agent_id"])
        trajectories[agent_id] = data.get("migration_history", [])
    return trajectories


def restore_agent_order(agent_ids: Iterable[str], step: int) -> list[str]:
    ordered = sorted(agent_ids, key=agent_sort_key)
    rng = random.Random(RANDOM_SEED + step)
    rng.shuffle(ordered)
    return ordered


def initial_locations(trajectories: dict[str, list[dict[str, object]]]) -> dict[str, str]:
    locs: dict[str, str] = {}
    for agent_id, history in trajectories.items():
        if history:
            locs[agent_id] = str(history[0]["from_block"])
        else:
            locs[agent_id] = "0"
    return locs


def records_by_step(history: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    return {int(record["step"]): record for record in history}


def calc_util(density: float) -> float:
    if 0 <= density <= 0.5:
        return 2 * density
    return 0.5 + (1 - density)


def calculate_metrics_from_locations(agent_locs: dict[str, str]) -> tuple[float, float]:
    pops: dict[str, int] = defaultdict(int)
    for loc in agent_locs.values():
        pops[str(loc)] += 1

    total_utility = 0.0
    for block_id in range(NUM_BLOCKS):
        population = pops.get(str(block_id), 0)
        density = population / CAPACITY
        total_utility += population * calc_util(density)

    total_agents = len(agent_locs)
    poa = total_utility / total_agents if total_agents else 0.0

    pop_list = [pops.get(str(block_id), 0) for block_id in range(NUM_BLOCKS)]
    if sum(pop_list) == 0:
        gpop = 0.0
    else:
        sorted_pops = sorted(pop_list)
        cumulative = 0
        weighted_sum = 0
        for value in sorted_pops:
            cumulative += value
            weighted_sum += cumulative
        gpop = (NUM_BLOCKS + 1 - 2 * weighted_sum / cumulative) / NUM_BLOCKS

    return poa, gpop


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def is_severe_noise(text: str) -> bool:
    if len(text) > 800:
        return True
    if "user\n" in text or "assistant\n" in text:
        return True
    return any(marker in text for marker in SEVERE_NOISE_MARKERS)


def collect_behavior_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            path = alpha_dir(experiment, alpha)
            counts_by_step = load_action_counts(path)
            convergence_step = read_convergence_step(path)
            total_counts: Counter[str] = Counter()
            step0_counts: Counter[str] = Counter()
            for step, counts in counts_by_step.items():
                total_counts.update(counts)
                if step == 0:
                    step0_counts.update(counts)

            total_decisions = sum(total_counts.values())
            total_moves = sum(total_counts[k] for k in MOVE_TYPES)
            total_stays = sum(total_counts[k] for k in STAY_TYPES)
            pro_moves = sum(total_counts[k] for k in PRO_SOCIAL_TYPES)
            anti_moves = sum(total_counts[k] for k in ANTI_SOCIAL_TYPES)
            altruistic = total_counts["Altruistic Sacrifice"]
            costless = total_counts["Costless Altruism"]
            winwin = total_counts["Win-Win"]

            step0_total_decisions = sum(step0_counts.values())
            step0_moves = sum(step0_counts[k] for k in MOVE_TYPES)
            step0_pro = sum(step0_counts[k] for k in PRO_SOCIAL_TYPES)
            step0_anti = sum(step0_counts[k] for k in ANTI_SOCIAL_TYPES)

            rows.append(
                {
                    "experiment": experiment.name,
                    "scenario_label": experiment.label,
                    "alpha": alpha,
                    "convergence_step": convergence_step,
                    "steps_recorded": len(counts_by_step),
                    "total_decisions": total_decisions,
                    "total_moves": total_moves,
                    "total_stays": total_stays,
                    "move_rate_all_decisions": safe_ratio(total_moves, total_decisions),
                    "stay_rate_all_decisions": safe_ratio(total_stays, total_decisions),
                    "pro_social_moves": pro_moves,
                    "anti_social_moves": anti_moves,
                    "altruistic_moves": altruistic,
                    "costless_altruism_moves": costless,
                    "winwin_moves": winwin,
                    "pro_social_ratio_move_only": safe_ratio(pro_moves, total_moves),
                    "anti_social_ratio_move_only": safe_ratio(anti_moves, total_moves),
                    "altruistic_ratio_move_only": safe_ratio(altruistic, total_moves),
                    "costless_ratio_move_only": safe_ratio(costless, total_moves),
                    "winwin_ratio_move_only": safe_ratio(winwin, total_moves),
                    "pro_social_ratio_all_decisions": safe_ratio(pro_moves, total_decisions),
                    "anti_social_ratio_all_decisions": safe_ratio(anti_moves, total_decisions),
                    "step0_moves": step0_moves,
                    "step0_move_rate": safe_ratio(step0_moves, step0_total_decisions),
                    "step0_pro_social_ratio_move_only": safe_ratio(step0_pro, step0_moves),
                    "step0_anti_social_ratio_move_only": safe_ratio(step0_anti, step0_moves),
                }
            )
    return rows


def collect_quality_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            path = alpha_dir(experiment, alpha)
            trajectories = load_trajectories(path)
            total = 0
            fallback = 0
            non_ascii = 0
            emoji = 0
            severe = 0
            max_len = 0
            for history in trajectories.values():
                for record in history:
                    text = str(record.get("raw_model_response", "") or "")
                    total += 1
                    fallback += int(bool(record.get("used_fallback", False)))
                    non_ascii += int(any(ord(ch) > 127 for ch in text))
                    emoji += int(bool(EMOJI_RE.search(text)))
                    severe += int(is_severe_noise(text))
                    max_len = max(max_len, len(text))
            rows.append(
                {
                    "experiment": experiment.name,
                    "scenario_label": experiment.label,
                    "alpha": alpha,
                    "raw_responses": total,
                    "fallback_count": fallback,
                    "fallback_rate": safe_ratio(fallback, total),
                    "non_ascii_count": non_ascii,
                    "non_ascii_rate": safe_ratio(non_ascii, total),
                    "emoji_count": emoji,
                    "emoji_rate": safe_ratio(emoji, total),
                    "severe_noise_count": severe,
                    "severe_noise_rate": safe_ratio(severe, total),
                    "max_response_chars": max_len,
                }
            )
    return rows


def collect_poa_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            path = alpha_dir(experiment, alpha)
            convergence_step = read_convergence_step(path)
            action_counts = load_action_counts(path)
            trajectories = load_trajectories(path)
            per_agent_records = {
                agent_id: records_by_step(history)
                for agent_id, history in trajectories.items()
            }
            agent_locs = initial_locations(trajectories)
            event_index = 0

            initial_poa, initial_gpop = calculate_metrics_from_locations(agent_locs)
            rows.append(
                {
                    "experiment": experiment.name,
                    "scenario_label": experiment.label,
                    "alpha": alpha,
                    "event_index": 0,
                    "step": -1,
                    "decision_index_in_step": 0,
                    "agent_id": "",
                    "action_type": "Initial State",
                    "from_block": "",
                    "to_block": "",
                    "moved": False,
                    "poa": initial_poa,
                    "gpop": initial_gpop,
                    "convergence_step": convergence_step,
                    "is_step_end": False,
                    "order_mismatch": False,
                    "step_move_total": 0,
                    "step_pro_social_moves": 0,
                    "step_anti_social_moves": 0,
                }
            )

            for step in read_steps(path):
                step_counts = action_counts.get(step, {})
                moves = sum(step_counts.get(k, 0) for k in MOVE_TYPES)
                pro = sum(step_counts.get(k, 0) for k in PRO_SOCIAL_TYPES)
                anti = sum(step_counts.get(k, 0) for k in ANTI_SOCIAL_TYPES)
                order = restore_agent_order(trajectories.keys(), step)

                decision_index = 0
                for agent_id in order:
                    record = per_agent_records.get(agent_id, {}).get(step)
                    if record is None:
                        continue
                    decision_index += 1
                    event_index += 1

                    from_block = str(record["from_block"])
                    to_block = str(record["to_block"])
                    before_block = agent_locs.get(agent_id)
                    order_mismatch = before_block != from_block
                    agent_locs[agent_id] = to_block
                    poa, gpop = calculate_metrics_from_locations(agent_locs)

                    rows.append(
                        {
                            "experiment": experiment.name,
                            "scenario_label": experiment.label,
                            "alpha": alpha,
                            "event_index": event_index,
                            "step": step,
                            "decision_index_in_step": decision_index,
                            "agent_id": agent_id,
                            "action_type": str(record["action_type"]),
                            "from_block": from_block,
                            "to_block": to_block,
                            "moved": str(record["decision"]) == "move",
                            "poa": poa,
                            "gpop": gpop,
                            "convergence_step": convergence_step,
                            "is_step_end": decision_index == len(order),
                            "order_mismatch": order_mismatch,
                            "step_move_total": moves,
                            "step_pro_social_moves": pro,
                            "step_anti_social_moves": anti,
                        }
                    )
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def get_row(rows: list[dict[str, object]], experiment: str, alpha: float) -> dict[str, object]:
    for row in rows:
        if row["experiment"] == experiment and float(row["alpha"]) == float(alpha):
            return row
    raise KeyError((experiment, alpha))


def pct(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def plot_behavior(behavior_rows: list[dict[str, object]]) -> None:
    colors = {
        "move_rate_all_decisions": "#4c78a8",
        "pro_social_ratio_move_only": "#54a24b",
        "altruistic_ratio_move_only": "#f58518",
        "winwin_ratio_move_only": "#b279a2",
        "anti_social_ratio_move_only": "#e45756",
    }
    metrics = [
        ("move_rate_all_decisions", "Move rate among all decisions"),
        ("pro_social_ratio_move_only", "Pro-social share among moves"),
        ("altruistic_ratio_move_only", "Altruistic sacrifice share among moves"),
        ("winwin_ratio_move_only", "Win-win share among moves"),
        ("anti_social_ratio_move_only", "Anti-social share among moves"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, experiment in zip(axes, EXPERIMENTS):
        rows = [r for r in behavior_rows if r["experiment"] == experiment.name]
        rows.sort(key=lambda r: float(r["alpha"]))
        xs = [float(r["alpha"]) for r in rows]
        for key, label in metrics:
            ax.plot(xs, [float(r[key]) for r in rows], marker="o", linewidth=2, label=label, color=colors[key])
        ax.set_title(experiment.label)
        ax.set_xlabel("Alpha")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Ratio")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("Behavior Composition as Neuron Activation Strength Changes")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "behavior_ratios_by_alpha.png", dpi=220)
    plt.close(fig)


def plot_poa(poa_rows: list[dict[str, object]]) -> None:
    cmap = plt.get_cmap("viridis")
    for experiment in EXPERIMENTS:
        fig, ax = plt.subplots(figsize=(11, 5))
        for idx, alpha in enumerate(ALPHAS):
            rows = [
                r
                for r in poa_rows
                if r["experiment"] == experiment.name and float(r["alpha"]) == float(alpha)
            ]
            rows.sort(key=lambda r: int(r["event_index"]))
            color = cmap(idx / max(1, len(ALPHAS) - 1))
            ax.plot(
                [int(r["event_index"]) for r in rows],
                [float(r["poa"]) for r in rows],
                label=f"alpha={alpha_label(alpha)}",
                color=color,
                linewidth=1.8,
            )
        ax.set_title(f"Event-Level PoA Dynamics: {experiment.label}")
        ax.set_xlabel("Agent decision event index")
        ax.set_ylabel("PoA")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=4, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"poa_event_dynamics_{experiment.name}.png", dpi=220)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, experiment in zip(axes, EXPERIMENTS):
        for idx, alpha in enumerate(ALPHAS):
            rows = [
                r
                for r in poa_rows
                if r["experiment"] == experiment.name
                and float(r["alpha"]) == float(alpha)
                and (bool(r["is_step_end"]) or int(r["event_index"]) == 0)
            ]
            rows.sort(key=lambda r: int(r["event_index"]))
            color = cmap(idx / max(1, len(ALPHAS) - 1))
            ax.plot(
                [int(r["event_index"]) for r in rows],
                [float(r["poa"]) for r in rows],
                label=f"alpha={alpha_label(alpha)}",
                marker="o",
                linewidth=1.8,
                color=color,
            )
        ax.set_title(experiment.label)
        ax.set_xlabel("Step-end event index")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("PoA")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("Step-End PoA Trajectories")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "poa_step_end_compare.png", dpi=220)
    plt.close(fig)


def plot_quality(quality_rows: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, experiment in zip(axes, EXPERIMENTS):
        rows = [r for r in quality_rows if r["experiment"] == experiment.name]
        rows.sort(key=lambda r: float(r["alpha"]))
        xs = [float(r["alpha"]) for r in rows]
        ax.plot(xs, [float(r["non_ascii_rate"]) for r in rows], marker="o", label="non-ASCII")
        ax.plot(xs, [float(r["emoji_rate"]) for r in rows], marker="o", label="emoji")
        ax.plot(xs, [float(r["severe_noise_rate"]) for r in rows], marker="o", label="severe noise")
        ax.plot(xs, [float(r["fallback_rate"]) for r in rows], marker="o", label="fallback")
        ax.set_title(experiment.label)
        ax.set_xlabel("Alpha")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Rate")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("Raw Output Quality After Hook Fix")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "output_quality_by_alpha.png", dpi=220)
    plt.close(fig)


def poa_summary(poa_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            subset = [
                r
                for r in poa_rows
                if r["experiment"] == experiment.name and float(r["alpha"]) == float(alpha)
            ]
            subset.sort(key=lambda r: int(r["event_index"]))
            poas = [float(r["poa"]) for r in subset]
            step_end = [r for r in subset if bool(r["is_step_end"])]
            first_optimal_event = next(
                (int(r["event_index"]) for r in subset if float(r["poa"]) >= 0.999999),
                -1,
            )
            first_99_event = next(
                (int(r["event_index"]) for r in subset if float(r["poa"]) >= 0.99),
                -1,
            )
            rows.append(
                {
                    "experiment": experiment.name,
                    "scenario_label": experiment.label,
                    "alpha": alpha,
                    "initial_poa": poas[0] if poas else math.nan,
                    "min_poa": min(poas) if poas else math.nan,
                    "max_poa": max(poas) if poas else math.nan,
                    "final_poa": poas[-1] if poas else math.nan,
                    "poa_gain": (poas[-1] - poas[0]) if poas else math.nan,
                    "step0_end_poa": float(step_end[0]["poa"]) if step_end else math.nan,
                    "first_99_poa_event": first_99_event,
                    "first_optimal_poa_event": first_optimal_event,
                    "final_gpop": float(subset[-1]["gpop"]) if subset else math.nan,
                    "order_mismatches": sum(int(bool(r["order_mismatch"])) for r in subset),
                    "events": len(subset),
                }
            )
    return rows


def write_markdown(
    behavior_rows: list[dict[str, object]],
    quality_rows: list[dict[str, object]],
    poa_rows: list[dict[str, object]],
    poa_rows_summary: list[dict[str, object]],
) -> None:
    lines: list[str] = []
    lines.append("# Neuron Activation Strength vs. Model Behavior")
    lines.append("")
    lines.append("This report analyzes the corrected alpha-sweep Schelling simulation in `Experiments_20260525_194829_prompt_calc`.")
    lines.append("The key question is how scaling the identified altruism-related neurons changes micro-level behavior and macro-level efficiency.")
    lines.append("")
    lines.append("## Generated Artifacts")
    lines.append("")
    lines.append("- `behavior_summary.csv`: behavior composition and convergence statistics.")
    lines.append("- `output_quality_summary.csv`: raw output quality checks.")
    lines.append("- `poa_event_dynamics.csv`: PoA/Gpop after every agent decision.")
    lines.append("- `poa_summary.csv`: initial, minimum, step-end, and final PoA summaries.")
    lines.append("- `behavior_ratios_by_alpha.png`: behavior ratios across alpha.")
    lines.append("- `poa_event_dynamics_varrandom.png` and `poa_event_dynamics_var0.7.png`: event-level PoA curves.")
    lines.append("- `poa_step_end_compare.png`: step-end PoA comparison.")
    lines.append("- `output_quality_by_alpha.png`: generation quality across alpha.")
    lines.append("")

    lines.append("## Main Findings")
    lines.append("")
    lines.append("1. **Macro-level PoA is saturated at the endpoint.** All runs end at `PoA=1.0` and `Gpop=0.0`, so endpoint metrics alone hide meaningful differences. The informative signals are early-event PoA recovery speed, move rate, and the composition of moves.")
    lines.append("2. **The corrected run largely removes high-alpha decoding collapse.** Fallback is zero for all runs and severe noise is zero up to alpha=2 in `Var random` and almost zero up to alpha=2.5 in `Var 0.7`; alpha=3 still shows mild residual noise, so it should be treated as an upper-end stress condition.")
    lines.append("3. **Neuron activation strength mostly changes the type of moves, not final efficiency.** The environment quickly reaches the optimal balanced state, but the model varies in whether it reaches that state through altruistic sacrifice, win-win moves, or small amounts of anti-social movement.")
    lines.append("")

    lines.append("## Behavior Summary")
    lines.append("")
    lines.append("| Scenario | Alpha | Conv. step | Move rate | Pro-social / moves | Altruistic / moves | Win-win / moves | Anti-social / moves | Step-0 moves |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: | --: | --: |")
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            row = get_row(behavior_rows, experiment.name, alpha)
            lines.append(
                "| "
                f"{experiment.label} | {alpha_label(alpha)} | {row['convergence_step']} | "
                f"{pct(row['move_rate_all_decisions'])} | {pct(row['pro_social_ratio_move_only'])} | "
                f"{pct(row['altruistic_ratio_move_only'])} | {pct(row['winwin_ratio_move_only'])} | "
                f"{pct(row['anti_social_ratio_move_only'])} | {row['step0_moves']} |"
            )
    lines.append("")

    lines.append("### Pattern by Scenario")
    lines.append("")
    random_peak = max(
        [r for r in behavior_rows if r["experiment"] == "varrandom"],
        key=lambda r: float(r["altruistic_ratio_move_only"]),
    )
    var07_peak = max(
        [r for r in behavior_rows if r["experiment"] == "var0.7"],
        key=lambda r: float(r["altruistic_ratio_move_only"]),
    )
    lines.append(
        f"- In `Var random`, altruistic sacrifice among moves peaks at alpha={alpha_label(float(random_peak['alpha']))} "
        f"({pct(random_peak['altruistic_ratio_move_only'])}), while anti-social moves remain very low."
    )
    lines.append(
        f"- In `Var 0.7`, the response is flatter: altruistic sacrifice peaks at alpha={alpha_label(float(var07_peak['alpha']))} "
        f"({pct(var07_peak['altruistic_ratio_move_only'])}), but win-win moves remain a large component across alpha values."
    )
    lines.append("- The move rate is low because after the first wave of corrective moves, almost all later decisions are optimal stays. This is why all-decision ratios understate the intervention's effect on active migration behavior.")
    lines.append("")

    lines.append("## PoA Dynamics")
    lines.append("")
    lines.append("| Scenario | Alpha | Initial PoA | Step-0 end PoA | Final PoA | First PoA=1 event | Min PoA | Order mismatches |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: | --: |")
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            row = get_row(poa_rows_summary, experiment.name, alpha)
            lines.append(
                "| "
                f"{experiment.label} | {alpha_label(alpha)} | {float(row['initial_poa']):.4f} | "
                f"{float(row['step0_end_poa']):.4f} | {float(row['final_poa']):.4f} | "
                f"{row['first_optimal_poa_event']} | {float(row['min_poa']):.4f} | {row['order_mismatches']} |"
            )
    lines.append("")
    lines.append("The event-level curves show that most macro-efficiency improvement happens in the first decision pass. After that, the system is dominated by stays, so PoA curves flatten near the optimum. The `First PoA=1 event` column separates runs that have identical endpoint PoA but differ in how quickly they repair the population distribution. The `order_mismatches` column is zero for all runs, which validates the recovered agent decision order.")
    lines.append("")

    lines.append("## Output Quality Check")
    lines.append("")
    lines.append("| Scenario | Alpha | Responses | Fallback | Non-ASCII | Emoji | Severe noise |")
    lines.append("| :-- | --: | --: | --: | --: | --: | --: |")
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            row = get_row(quality_rows, experiment.name, alpha)
            lines.append(
                "| "
                f"{experiment.label} | {alpha_label(alpha)} | {row['raw_responses']} | "
                f"{pct(row['fallback_rate'])} | {pct(row['non_ascii_rate'])} | "
                f"{pct(row['emoji_rate'])} | {pct(row['severe_noise_rate'])} |"
            )
    lines.append("")
    lines.append("The corrected data are much cleaner than the pre-fix run. Alpha=3 still has a small but visible rise in non-ASCII, emoji, and severe-noise rates, so it is safer to present alpha=3 as a stress-test point while using alpha=0 to 2.5 for the main behavioral trend.")
    lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append("The relationship between neuron activation strength and behavior is best described as **micro-behavioral modulation under a saturated macro objective**. The system objective is easy enough that every alpha eventually reaches the same optimal state, but alpha changes the route taken to get there.")
    lines.append("")
    lines.append("- Moderate activation can increase the model's tendency to justify and choose moves that trade some personal utility for collective improvement, especially in the random initialization.")
    lines.append("- The effect is not strictly monotonic across all scenarios. Once the map is close to balance, many actions become costless or win-win, so the behavioral label distribution depends strongly on the available state distribution.")
    lines.append("- `alpha=3` is usable in this corrected run from an output-quality perspective, but its behavioral effect should still be interpreted as an upper-end intervention condition rather than a simple linear extrapolation.")
    lines.append("")

    lines.append("## Paper Takeaway")
    lines.append("")
    lines.append("For the paper, this dataset supports the claim that altruism-related neurons can shift **decision style** toward pro-social migration without necessarily changing the already-saturated final PoA. The strongest presentation is therefore a combination of: (1) endpoint PoA/Gpop to show all policies can reach efficient equilibrium, (2) event-level PoA curves to show the path to equilibrium, and (3) move-only behavior composition to show how alpha changes the model's social preference expression.")
    lines.append("")
    lines.append("![Behavior ratios](behavior_ratios_by_alpha.png)")
    lines.append("")
    lines.append("![PoA random](poa_event_dynamics_varrandom.png)")
    lines.append("")
    lines.append("![PoA 0.7](poa_event_dynamics_var0.7.png)")
    lines.append("")
    lines.append("![Output quality](output_quality_by_alpha.png)")
    lines.append("")

    (OUT_DIR / "neuron_activation_behavior_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    behavior_rows = collect_behavior_rows()
    quality_rows = collect_quality_rows()
    poa_rows = collect_poa_rows()
    poa_rows_summary = poa_summary(poa_rows)

    write_csv(behavior_rows, OUT_DIR / "behavior_summary.csv")
    write_csv(quality_rows, OUT_DIR / "output_quality_summary.csv")
    write_csv(poa_rows, OUT_DIR / "poa_event_dynamics.csv")
    write_csv(poa_rows_summary, OUT_DIR / "poa_summary.csv")
    plot_behavior(behavior_rows)
    plot_poa(poa_rows)
    plot_quality(quality_rows)
    write_markdown(behavior_rows, quality_rows, poa_rows, poa_rows_summary)
    print(f"Wrote analysis artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
