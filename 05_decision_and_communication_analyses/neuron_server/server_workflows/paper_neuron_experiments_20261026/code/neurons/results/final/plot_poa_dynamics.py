#!/usr/bin/env python3
"""Plot decision-event-level PoA dynamics for the final Schelling experiments."""

from __future__ import annotations

import csv
import json
import re
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "results" / "final"
EMERGENCE_DIR = ROOT / "emergence_of_altruism"
ALPHAS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
NUM_BLOCKS = 9
CAPACITY = 50
RANDOM_SEED = 42
PRO_SOCIAL_TYPES = {"Altruistic Sacrifice", "Costless Altruism", "Win-Win"}
ANTI_SOCIAL_TYPES = {"Selfish Gain", "Inadvertent Sabotage", "Lose-Lose"}
MOVE_EXCLUDE_MARKERS = ("Stay", "Unknown")


@dataclass(frozen=True)
class Experiment:
    name: str
    scenario: str
    root: Path
    report: Path


EXPERIMENTS = [
    Experiment(
        name="varrandom",
        scenario="no_bbs_varrandom",
        root=EMERGENCE_DIR
        / "Experiments_20260518_173514_prompt_calc"
        / "Qwen"
        / "Qwen2.5-7B-Instruct"
        / "no_bbs_varrandom",
        report=FINAL_DIR / "random.md",
    ),
    Experiment(
        name="var0.7",
        scenario="no_bbs_var0.7",
        root=EMERGENCE_DIR
        / "Experiments_20260519_164800_prompt_calc"
        / "Qwen"
        / "Qwen2.5-7B-Instruct"
        / "no_bbs_var0.7",
        report=FINAL_DIR / "0.7.md",
    ),
]


def alpha_label(alpha: float) -> str:
    return str(int(alpha)) if float(alpha).is_integer() else str(alpha)


def alpha_dir(root: Path, alpha: float) -> Path:
    return root / f"alpha_{alpha_label(alpha)}"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_convergence_step(path: Path) -> int:
    state_file = path / "simulation_state.json"
    if not state_file.exists():
        return -1
    return int(load_json(state_file).get("convergence_step", -1))


def read_steps(path: Path) -> list[int]:
    counts_file = path / "action_counts_with_steps.json"
    if not counts_file.exists():
        return []
    data = load_json(counts_file)
    return sorted(int(row["step"]) for row in data)


def load_action_counts(path: Path) -> dict[int, dict[str, int]]:
    counts_file = path / "action_counts_with_steps.json"
    if not counts_file.exists():
        return {}
    return {
        int(row["step"]): {str(k): int(v) for k, v in row["counts"].items()}
        for row in load_json(counts_file)
    }


def agent_sort_key(agent_id: str) -> tuple[int, int | str]:
    match = re.search(r"\d+", agent_id)
    if match:
        return (0, int(match.group()))
    return (1, agent_id)


def load_trajectories(path: Path) -> dict[str, list[dict[str, object]]]:
    traj_dir = path / "trajectories"
    trajectories: dict[str, list[dict[str, object]]] = {}
    for traj_file in sorted(traj_dir.glob("R*.json"), key=lambda p: agent_sort_key(p.stem)):
        data = load_json(traj_file)
        agent_id = str(data["agent_profile"]["agent_id"])
        trajectories[agent_id] = data.get("migration_history", [])
    return trajectories


def restore_agent_order(agent_ids: Iterable[str], step: int, use_fixed_order: bool = False) -> list[str]:
    """Mirror src/simulation/engine.py ordering for simulation data."""
    ordered = sorted(agent_ids, key=agent_sort_key)
    if not use_fixed_order:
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


def move_total(counts: dict[str, int]) -> int:
    return sum(
        value
        for action, value in counts.items()
        if not any(marker in action for marker in MOVE_EXCLUDE_MARKERS)
    )


def count_selected(counts: dict[str, int], selected: set[str]) -> int:
    return sum(value for action, value in counts.items() if action in selected)


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for alpha in ALPHAS:
            path = alpha_dir(experiment.root, alpha)
            convergence_step = read_convergence_step(path)
            action_counts = load_action_counts(path)
            trajectories = load_trajectories(path)
            per_agent_records = {
                agent_id: records_by_step(history)
                for agent_id, history in trajectories.items()
            }
            agent_locs = initial_locations(trajectories)
            event_index = 0

            for step in read_steps(path):
                step_counts = action_counts.get(step, {})
                moves = move_total(step_counts)
                pro = count_selected(step_counts, PRO_SOCIAL_TYPES)
                anti = count_selected(step_counts, ANTI_SOCIAL_TYPES)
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
                            "scenario": experiment.scenario,
                            "alpha": alpha,
                            "alpha_label": alpha_label(alpha),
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
                            "is_convergence_step": step == convergence_step,
                            "is_step_end": decision_index == len(order),
                            "is_convergence_step_end": step == convergence_step
                            and decision_index == len(order),
                            "step_move_total": moves,
                            "step_pro_social_moves": pro,
                            "step_anti_social_moves": anti,
                            "step_pro_social_ratio": pro / moves if moves else 0.0,
                            "step_anti_social_ratio": anti / moves if moves else 0.0,
                            "order_mismatch": order_mismatch,
                        }
                    )
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "experiment",
        "scenario",
        "alpha",
        "event_index",
        "step",
        "decision_index_in_step",
        "agent_id",
        "action_type",
        "from_block",
        "to_block",
        "moved",
        "poa",
        "gpop",
        "convergence_step",
        "is_convergence_step",
        "is_step_end",
        "is_convergence_step_end",
        "step_move_total",
        "step_pro_social_moves",
        "step_anti_social_moves",
        "step_pro_social_ratio",
        "step_anti_social_ratio",
        "order_mismatch",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def rows_for(rows: Iterable[dict[str, object]], experiment_name: str) -> list[dict[str, object]]:
    return [row for row in rows if row["experiment"] == experiment_name]


def plot_single_experiment(rows: list[dict[str, object]], experiment: Experiment, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for alpha in ALPHAS:
        alpha_rows = [
            row
            for row in rows
            if row["experiment"] == experiment.name and row["alpha"] == alpha
        ]
        alpha_rows.sort(key=lambda row: int(row["event_index"]))
        if not alpha_rows:
            continue
        ax.plot(
            [row["event_index"] for row in alpha_rows],
            [row["poa"] for row in alpha_rows],
            linewidth=1.8,
            label=f"alpha={alpha_label(alpha)}",
        )
    ax.set_title(f"Decision-Level PoA Dynamics ({experiment.name})")
    ax.set_xlabel("Cumulative agent decisions")
    ax.set_ylabel("PoA")
    ax.set_ylim(0.86, 1.01)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_comparison(rows: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
    for ax, experiment in zip(axes, EXPERIMENTS):
        for alpha in ALPHAS:
            alpha_rows = [
                row
                for row in rows
                if row["experiment"] == experiment.name and row["alpha"] == alpha
            ]
            alpha_rows.sort(key=lambda row: int(row["event_index"]))
            if not alpha_rows:
                continue
            ax.plot(
                [row["event_index"] for row in alpha_rows],
                [row["poa"] for row in alpha_rows],
                linewidth=1.8,
                label=f"alpha={alpha_label(alpha)}",
            )
        ax.set_title(experiment.name)
        ax.set_xlabel("Cumulative agent decisions")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("PoA")
    axes[0].set_ylim(0.86, 1.01)
    axes[1].legend(ncol=2, fontsize=9, loc="lower left")
    fig.suptitle("Decision-Level PoA Dynamics Across Initial Distribution Conditions")
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def parse_report_expectations(path: Path) -> dict[float, tuple[float, float]]:
    expectations: dict[float, tuple[float, float]] = {}
    pattern = re.compile(
        r"\|\s*\*\*.*alpha=(?P<alpha>[0-9.]+)\)\*\*\s*"
        r"\|\s*(?P<poa>[0-9.]+)\s*\|\s*(?P<gpop>[0-9.]+)\s*\|"
    )
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            expectations[float(match.group("alpha"))] = (
                float(match.group("poa")),
                float(match.group("gpop")),
            )
    return expectations


def convergence_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if row["is_convergence_step_end"]]


def validate_against_reports(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        expected = parse_report_expectations(experiment.report)
        for row in convergence_rows(rows_for(rows, experiment.name)):
            alpha = float(row["alpha"])
            expected_poa, expected_gpop = expected.get(alpha, (None, None))
            poa_ok = expected_poa is not None and round(float(row["poa"]), 4) == expected_poa
            gpop_ok = expected_gpop is not None and round(float(row["gpop"]), 4) == expected_gpop
            results.append(
                {
                    "experiment": experiment.name,
                    "alpha": alpha,
                    "step": row["step"],
                    "computed_poa": float(row["poa"]),
                    "expected_poa": expected_poa,
                    "computed_gpop": float(row["gpop"]),
                    "expected_gpop": expected_gpop,
                    "ok": poa_ok and gpop_ok,
                }
            )
    return results


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def alpha3_sequence(rows: list[dict[str, object]], experiment_name: str, metric: str) -> str:
    selected = [
        row
        for row in rows
        if row["experiment"] == experiment_name
        and row["alpha"] == 3
        and row["is_step_end"]
    ]
    selected.sort(key=lambda row: int(row["step"]))
    return " -> ".join(format_metric(float(row[metric])) for row in selected)


def ceiling_summary(rows: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {"final": 0, "all_steps": 0})
    for experiment in EXPERIMENTS:
        exp_rows = rows_for(rows, experiment.name)
        for alpha in ALPHAS:
            alpha_rows = [row for row in exp_rows if row["alpha"] == alpha]
            if not alpha_rows:
                continue
            if any(row["is_convergence_step_end"] and round(float(row["poa"]), 4) == 1.0 for row in alpha_rows):
                summary[experiment.name]["final"] += 1
            if alpha_rows and all(round(float(row["poa"]), 4) == 1.0 for row in alpha_rows):
                summary[experiment.name]["all_steps"] += 1
    return summary


def alpha3_behavior_summary(rows: list[dict[str, object]], experiment_name: str) -> tuple[float, float]:
    selected = [
        row
        for row in rows
        if row["experiment"] == experiment_name
        and row["alpha"] == 3
        and row["is_step_end"]
    ]
    if not selected:
        return 0.0, 0.0
    avg_anti = sum(float(row["step_anti_social_ratio"]) for row in selected) / len(selected)
    avg_pro = sum(float(row["step_pro_social_ratio"]) for row in selected) / len(selected)
    return avg_pro, avg_anti


def write_analysis(rows: list[dict[str, object]], validations: list[dict[str, object]], path: Path) -> None:
    ceiling = ceiling_summary(rows)
    all_valid = all(item["ok"] for item in validations)
    mismatch_count = sum(1 for row in rows if row["order_mismatch"])
    lines = [
        "# Decision-Level POA Dynamic Analysis",
        "",
        "## 核心结论",
        "",
        "- 本版曲线以每个 agent 决策为一个点：恢复 step 内 agent 顺序后，每应用一次 `to_block` 就立即重算一次 PoA/Gpop。",
        "- `PoA=1.0000` 大量出现并不意味着实验没有价值，而是说明当前 Schelling 设置下宏观效率指标存在明显天花板效应。中低强度 alpha 很快把人口分布推到近最优密度，因此终点 PoA/Gpop 区分度不足。",
        "- `alpha=3.0` 的结果支持“过强神经元放大会破坏多智能体协调”的解释：它在两种初始分布下都出现更低的终点 PoA、更高的 Gpop，以及更高的反社会移动比例。",
        "",
        "## 顺序恢复方法",
        "",
        "- 原始 trajectory 没有显式保存 step 内决策序号，但仿真引擎是确定性的：先按 agent id 的数字部分排序，再在非固定顺序模式下使用 `random.seed(random_seed + step)` 和 `random.shuffle(agents)`。",
        "- 当前两批实验的 `simulation.log` 显示为随机执行顺序，且 `config.yaml` 中 `random_seed=42`，所以可以用相同规则恢复每个 step 的 agent 顺序。",
        f"- 重放校验中发现 `{mismatch_count}` 个 `from_block` 与恢复状态不一致的事件；为 0 表示恢复顺序与轨迹状态一致。",
        "",
        "## 输出文件",
        "",
        "- `poa_dynamics.csv`：逐实验、逐 alpha、逐 agent 决策事件的 PoA/Gpop 与 step 行为比例。",
        "- `poa_dynamics_varrandom.png`：`varrandom` 条件下 7 条 alpha 事件级动态曲线。",
        "- `poa_dynamics_var0.7.png`：`var0.7` 条件下 7 条 alpha 事件级动态曲线。",
        "- `poa_dynamics_compare.png`：两种初始分布条件的并排对比图。",
        "",
        "## POA 天花板现象",
        "",
    ]
    for experiment in EXPERIMENTS:
        summary = ceiling[experiment.name]
        lines.append(
            f"- `{experiment.name}`：7 个 alpha 中有 {summary['final']} 个在收敛步达到 `PoA=1.0000`；其中 {summary['all_steps']} 个 alpha 在所有记录 step 上都保持 `PoA=1.0000`。"
        )
    lines.extend(
        [
            "",
            "这说明当前设置更适合证明“适中干预足以达到宏观最优或近最优”，但不适合仅通过 PoA 证明 alpha 效应的单调性。事件级曲线可以展示到达天花板的过程；论文中建议把 PoA 作为宏观 sanity check，同时突出行为组成的变化，例如 Altruistic、Win-Win、Lose-Lose 和 Egoistic 的比例。",
            "",
            "## alpha=3.0 的动态表现",
            "",
        ]
    )
    for experiment in EXPERIMENTS:
        exp_rows = [
            row
            for row in rows
            if row["experiment"] == experiment.name and row["alpha"] == 3
            and row["is_step_end"]
        ]
        exp_rows.sort(key=lambda row: int(row["step"]))
        final_row = next(row for row in exp_rows if row["is_convergence_step_end"])
        avg_pro, avg_anti = alpha3_behavior_summary(rows, experiment.name)
        lines.append(
            f"- `{experiment.name}`：各 step 结束处的 PoA 序列为 `{alpha3_sequence(rows, experiment.name, 'poa')}`；Gpop 序列为 `{alpha3_sequence(rows, experiment.name, 'gpop')}`。收敛步 step={final_row['step']} 结束时 PoA={format_metric(float(final_row['poa']))}、Gpop={format_metric(float(final_row['gpop']))}；逐 step 平均亲社会移动比例为 {avg_pro * 100:.1f}%，反社会移动比例为 {avg_anti * 100:.1f}%。"
        )
    lines.extend(
        [
            "",
            "解释上，可以把 `alpha=3.0` 描述为过强放大：它没有简单地增加利他牺牲，而是改变了模型对局部效用、集体效用和他人行动的权衡，使迁移行为更激进、更不稳定。宏观上表现为更难维持每个 block 接近 0.5 的最优密度；微观上表现为 Lose-Lose/Egoistic 等反社会移动上升。",
            "",
            "## 建议展示方式",
            "",
            "1. 主文表格保留 `PoA` 与 `Gpop`，但明确说明这些指标在当前任务上容易饱和。",
            "2. 在表格旁增加事件级 `poa_dynamics_compare.png` 或两张单场景曲线，强调中低 alpha 如何快速到达天花板、`alpha=3.0` 如何在 agent 决策过程中偏离天花板。",
            "3. 用行为组成热图或表格解释天花板下仍存在的差异：中等 alpha 的差别更多体现在 Altruistic 与 Win-Win 的组成，而不是终点 PoA。",
            "4. 若后续想增强第三部分的说服力，可以补充更困难的初始分布、更长 `max_steps` 或更高人口不均衡条件，降低 PoA 饱和概率。",
            "",
            "## 校验结果",
            "",
        ]
    )
    lines.append(
        "- 收敛步结束事件的 POA/Gpop 与 `random.md`、`0.7.md` 的表格值"
        + ("全部一致。" if all_valid else "存在不一致，需要复查。")
    )
    lines.append("")
    lines.append("| Experiment | alpha | step | computed PoA | report PoA | computed Gpop | report Gpop | OK |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for item in validations:
        lines.append(
            f"| {item['experiment']} | {alpha_label(float(item['alpha']))} | {item['step']} | "
            f"{format_metric(item['computed_poa'])} | {item['expected_poa']:.4f} | "
            f"{format_metric(item['computed_gpop'])} | {item['expected_gpop']:.4f} | "
            f"{'yes' if item['ok'] else 'no'} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = collect_rows()
    if not rows:
        raise RuntimeError("No PoA rows were collected. Check experiment paths.")

    write_csv(rows, FINAL_DIR / "poa_dynamics.csv")
    for experiment in EXPERIMENTS:
        plot_single_experiment(
            rows,
            experiment,
            FINAL_DIR / f"poa_dynamics_{experiment.name}.png",
        )
    plot_comparison(rows, FINAL_DIR / "poa_dynamics_compare.png")

    validations = validate_against_reports(rows)
    write_analysis(rows, validations, FINAL_DIR / "poa_dynamics_analysis.md")

    if not all(item["ok"] for item in validations):
        raise RuntimeError("Validation against final markdown reports failed.")

    print(f"Wrote {len(rows)} dynamic rows to {FINAL_DIR / 'poa_dynamics.csv'}")
    print("Validation passed for convergence-step PoA/Gpop values.")


if __name__ == "__main__":
    main()
