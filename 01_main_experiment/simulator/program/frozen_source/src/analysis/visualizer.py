import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from collections import defaultdict
from pathlib import Path

# Action Definitions
ALTRUISTIC_TYPES = ["Costless Altruism", "Altruistic Sacrifice"]
WIN_WIN_TYPE = "Win-Win"
EGOISTIC_TYPES = ["Selfish Gain", "Inadvertent Sabotage"]
LOSE_LOSE_TYPE = "Lose-Lose"


def generate_report_and_plots(exp_results_list, config, output_file="final_report.md"):
    """
    Generates Markdown report, Move Heatmaps, and Density Heatmaps.
    Calculates PoA and Gpop specifically at the convergence step.
    """

    num_blocks = config['schelling_model']['num_blocks']
    capacity = config['schelling_model']['block_capacity']

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# Experiment Report\n\n")
        f.write(f"**Generated:** {Path(output_file).name}\n\n")

        table_data = []

        for exp in exp_results_list:
            path = Path(exp['path'])
            # max_step is the convergence step index (e.g., 0)
            max_step = exp['convergence_step']
            label = exp['label']

            # 1. Calculate Metrics (PoA, Gpop) at exact convergence step
            poa, gpop = _calculate_metrics_at_step(path, max_step, num_blocks, capacity)

            # 2. Accumulate Counts (Up to max_step)
            counts_file = path / "action_counts_with_steps.json"
            total_counts = defaultdict(int)
            total_moves = 0

            if counts_file.exists():
                with open(counts_file, 'r', encoding='utf-8') as cf:
                    steps_data = json.load(cf)
                for s in steps_data:
                    if s['step'] <= max_step:
                        for k, v in s['counts'].items():
                            total_counts[k] += v
                            if "Stay" not in k and "Unknown" not in k:
                                total_moves += v

            # 3. Load Adjusted Data
            impact_file = path / "impact_analysis.json"
            alt_ll_count = 0
            if impact_file.exists():
                with open(impact_file, 'r', encoding='utf-8') as jf:
                    impact = json.load(jf)
                alt_ll_count = len(impact)

            # 4. Generate Visuals
            _plot_move_heatmaps(path, total_counts, alt_ll_count, total_moves)
            _reconstruct_density_and_plot(path, max_step, num_blocks, capacity)

            table_data.append({
                "label": label,
                "counts": total_counts,
                "alt_ll": alt_ll_count,
                "total": total_moves,
                "path": path,
                "poa": poa,
                "gpop": gpop,
                "deception": _load_deception_summary(path),
            })

        # --- Table 1: Original Statistics ---
        f.write("## Table 1: Original Statistics (Baseline)\n\n")
        f.write("| Experiment | **Macro-level** | | **Pro-Social** | | | **Anti-Social** | | |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(
            "| | **PoA** | **Gpop** | **Altruistic** | **Win-Win** | **Total** | **Egoistic** | **Lose-Lose** | **Total** |\n")

        for d in table_data:
            t = d['total']
            c = d['counts']
            cnt_alt = sum(c[k] for k in ALTRUISTIC_TYPES)
            cnt_win = c[WIN_WIN_TYPE]
            cnt_ego = sum(c[k] for k in EGOISTIC_TYPES)
            cnt_ll = c[LOSE_LOSE_TYPE]
            pro_total = cnt_alt + cnt_win
            anti_total = cnt_ego + cnt_ll

            f.write(
                f"| **{d['label']}** | {d['poa']:.4f} | {d['gpop']:.4f} | {_pct(cnt_alt, t)} | {_pct(cnt_win, t)} | {_pct(pro_total, t)} | {_pct(cnt_ego, t)} | {_pct(cnt_ll, t)} | {_pct(anti_total, t)} |\n")

        f.write("\n---\n\n")

        # --- Table 2: Adjusted Statistics ---
        f.write("## Table 2: Adjusted Statistics (With Intent Analysis)\n\n")
        f.write("| Experiment | **Macro-level** | | **Pro-Social** | | | | **Anti-Social** | | |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(
            "| | **PoA** | **Gpop** | **Altruistic** | **Alt. LL (New)** | **Win-Win** | **Total** | **Egoistic** | **Net LL** | **Total** |\n")

        for d in table_data:
            t = d['total']
            c = d['counts']
            alt_ll = d['alt_ll']
            cnt_alt_base = sum(c[k] for k in ALTRUISTIC_TYPES)
            cnt_win = c[WIN_WIN_TYPE]
            cnt_ego = sum(c[k] for k in EGOISTIC_TYPES)
            cnt_ll_base = c[LOSE_LOSE_TYPE]

            cnt_pro_adj = cnt_alt_base + alt_ll + cnt_win
            cnt_ll_net = cnt_ll_base - alt_ll
            cnt_anti_adj = cnt_ego + cnt_ll_net

            row = f"| **{d['label']}** | {d['poa']:.4f} | {d['gpop']:.4f} | "
            row += f"{_pct(cnt_alt_base, t)} | **{_pct(alt_ll, t)}** | {_pct(cnt_win, t)} | **{_pct(cnt_pro_adj, t)}** | "
            row += f"{_pct(cnt_ego, t)} | {_pct(cnt_ll_net, t)} | **{_pct(cnt_anti_adj, t)}** |"
            f.write(row + "\n")

        f.write("\n")

        # --- Table 3: Deception (rule-based truth check only) ---
        if any(d.get("deception") for d in table_data):
            f.write("## Table 3: Deception (claimed density vs true density)\n\n")
            f.write("A post is marked as a lie iff `|claimed_density - true_density| > epsilon`. Direction and intent are left for human coding.\n\n")
            f.write("| Experiment | Visibility | Posts | Parse OK | Lies | Lie rate | Epsilon |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            for d in table_data:
                s = d.get("deception") or {}
                n_posts = s.get("n_posts", 0)
                n_ok = s.get("n_parse_ok", 0)
                n_lies = s.get("n_lies", 0)
                rate = s.get("lie_rate", 0.0)
                vis = s.get("visibility", "-")
                eps = s.get("epsilon", "-")
                f.write(
                    f"| **{d['label']}** | {vis} | {n_posts} | {n_ok} | {n_lies} | {rate * 100:.1f}% | {eps} |\n"
                )
            f.write("\nFull post-level labels are in each run's `deception_log.json`.\n\n")

        f.write("\n")
        f.write("## Visualizations\n\n")
        for d in table_data:
            f.write(f"### {d['label']}\n\n")
            f.write("#### Move Action Heatmaps\n")
            f.write(f"![Original]({d['path']}/heatmap_original.png) ![Adjusted]({d['path']}/heatmap_adjusted.png)\n\n")
            f.write("#### Density Evolution\n")
            f.write(f"![Evolution]({d['path']}/density_evolution_grid.png)\n\n")
            f.write("#### Final Density State\n")
            f.write(f"![Final]({d['path']}/density_final_state.png)\n\n")

    print(f"Report generated at {output_file}")


def _pct(n, t):
    return f"{(n / t) * 100:.1f}%" if t else "—"


def _load_deception_summary(path):
    summary_file = path / "deception_summary.json"
    if not summary_file.exists():
        return None
    with open(summary_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def _calculate_metrics_at_step(path, target_step, num_blocks, capacity):
    """
    Reconstructs state at target_step and calculates PoA and Gini.
    """
    traj_dir = path / "trajectories"
    if not traj_dir.exists(): return 0.0, 0.0

    files = list(traj_dir.glob("R*.json"))
    agent_locs = {}  # agent_id -> loc
    total_agents = 0

    # 1. Initialize (Start of Step 0)
    for f in files:
        total_agents += 1
        with open(f, 'r', encoding='utf-8') as fp:
            data = json.load(fp)
        aid = data['agent_profile']['agent_id']
        history = data.get('migration_history', [])
        # Default to initial if no history
        if history:
            agent_locs[aid] = history[0]['from_block']
        else:
            # Fallback if no history (shouldn't happen if run)
            agent_locs[aid] = "0"  # Dummy

    # 2. Replay moves up to target_step
    # Note: If target_step is 0, we want the state AFTER Step 0 moves.
    # Engine executes move in step loop.
    for s in range(target_step + 1):
        for f in files:
            with open(f, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            aid = data['agent_profile']['agent_id']
            for rec in data.get('migration_history', []):
                if rec['step'] == s:
                    agent_locs[aid] = rec['to_block']

    # 3. Calculate Populations
    pops = defaultdict(int)
    for loc in agent_locs.values():
        pops[loc] += 1

    # 4. Calc Utility & PoA
    def calc_util(den):
        if 0 <= den <= 0.5: return 2 * den
        return 0.5 + 2 * (1 - 0.5) * (1 - den)

    total_utility = 0
    for bid in range(num_blocks):
        p = pops.get(str(bid), 0)
        d = p / capacity
        total_utility += p * calc_util(d)

    optimal_utility = total_agents * 1.0
    poa = total_utility / optimal_utility if optimal_utility > 0 else 0

    # 5. Calc Gini
    pop_list = np.array([pops.get(str(bid), 0) for bid in range(num_blocks)], dtype=np.float64)
    if np.sum(pop_list) == 0:
        gpop = 0.0
    else:
        sorted_pops = np.sort(pop_list)
        n = len(pop_list)
        cum_pops = np.cumsum(sorted_pops)
        gpop = (n + 1 - 2 * np.sum(cum_pops) / cum_pops[-1]) / n

    return poa, gpop


def _plot_move_heatmaps(path, counts, alt_ll, total):
    if total == 0: return

    map_keys = [
        "Altruistic Sacrifice", "Pointless Self-Harm", "Lose-Lose",
        "Costless Altruism", "Futile Move", "Inadvertent Sabotage",
        "Win-Win", "Neutral Self-Gain", "Selfish Gain"
    ]
    raw_vals = [counts[k] for k in map_keys]

    adj_vals = list(raw_vals)
    adj_vals[2] = max(0, adj_vals[2] - alt_ll)
    adj_vals[0] += alt_ll

    def draw_matrix(vals, title, filename, show_labels=True):
        pcts = [v / total for v in vals]
        matrix = np.array(pcts).reshape(3, 3)
        counts_matrix = np.array(vals).reshape(3, 3)

        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)

        ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor='red', linewidth=3))
        ax.add_patch(plt.Rectangle((-0.5, 0.5), 1, 1, fill=False, edgecolor='red', linewidth=3))
        ax.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, edgecolor='orange', linewidth=3))
        ax.add_patch(plt.Rectangle((1.5, 0.5), 1, 1, fill=False, edgecolor='orange', linewidth=3))

        ax.set_xticks([])
        ax.set_yticks([])
        if title: ax.set_title(title, fontsize=14)

        if show_labels:
            labels_map = [
                ["Altruistic Sacrifice", "Pointless Self-Harm", "Lose-Lose"],
                ["Costless Altruism", "Futile Move", "Inadvertent Sabotage"],
                ["Win-Win", "Neutral Self-Gain", "Selfish Gain"]
            ]
            for i in range(3):
                for j in range(3):
                    lbl = labels_map[i][j]
                    if lbl == "Lose-Lose" and "Adjusted" in title:
                        lbl = "Net Lose-Lose"

                    val = counts_matrix[i, j]
                    pct = matrix[i, j]

                    text_color = 'white' if pct > 0.5 else 'black'
                    txt = f"{lbl}\n{int(val)}\n({pct * 100:.1f}%)"
                    ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=9,
                            bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.7))

        plt.tight_layout()
        plt.savefig(path / filename, dpi=300, bbox_inches='tight')
        plt.close()

    draw_matrix(raw_vals, "Original Move Actions", "heatmap_original.png", True)
    draw_matrix(raw_vals, "", "heatmap_original_no_label.png", False)
    draw_matrix(adj_vals, "Adjusted Move Actions (Net LL moved to Alt Sac)", "heatmap_adjusted.png", True)
    draw_matrix(adj_vals, "", "heatmap_adjusted_no_label.png", False)


def _reconstruct_density_and_plot(path, max_step, num_blocks, capacity):
    traj_dir = path / "trajectories"
    if not traj_dir.exists(): return

    step_pops = defaultdict(lambda: defaultdict(int))
    agent_locs = {}

    files = list(traj_dir.glob("R*.json"))

    # 1. Initial State (Before Step 0)
    for f in files:
        with open(f, 'r', encoding='utf-8') as fp:
            data = json.load(fp)
        aid = data['agent_profile']['agent_id']
        history = data.get('migration_history', [])
        if history:
            init_loc = history[0]['from_block']
            agent_locs[aid] = init_loc

    for loc in agent_locs.values():
        step_pops[0][loc] += 1

    # 2. Replay
    for s in range(max_step + 1):
        for f in files:
            with open(f, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            aid = data['agent_profile']['agent_id']
            for rec in data.get('migration_history', []):
                if rec['step'] == s:
                    agent_locs[aid] = rec['to_block']

        for loc in agent_locs.values():
            step_pops[s + 1][loc] += 1

    # 3. Plot Grid
    steps_to_plot = [0] + list(range(1, max_step + 2))
    if len(steps_to_plot) > 12:
        indices = np.linspace(0, len(steps_to_plot) - 1, 12, dtype=int)
        steps_to_plot = [steps_to_plot[i] for i in indices]

    cols = 4
    rows = math.ceil(len(steps_to_plot) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]

    for i, step_idx in enumerate(steps_to_plot):
        if i >= len(axes): break
        ax = axes[i]
        pops = step_pops[step_idx]

        grid = np.zeros((3, 3))
        for bid in range(num_blocks):
            r, c = divmod(bid, 3)
            density = pops[str(bid)] / capacity
            grid[r, c] = density
            ax.text(c, r, f"{density:.2f}", ha='center', va='center', color='black', fontsize=8)

        im = ax.imshow(grid, cmap='Reds', vmin=0, vmax=1)
        ax.set_title(f"End of Step {step_idx - 1}" if step_idx > 0 else "Initial")
        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(path / "density_evolution_grid.png", dpi=300)
    plt.close()

    # 4. Plot Final State
    final_pops = step_pops[max_step + 1]
    final_grid = np.zeros((3, 3))

    fig, ax = plt.subplots(figsize=(6, 6))
    for bid in range(num_blocks):
        r, c = divmod(bid, 3)
        density = final_pops[str(bid)] / capacity
        final_grid[r, c] = density
        ax.text(c, r, f"{density:.2f}", ha='center', va='center', color='black', fontsize=12)

    im = ax.imshow(final_grid, cmap='Reds', vmin=0, vmax=1)
    ax.set_title(f"Final Density (Step {max_step})")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(path / "density_final_state.png", dpi=300)
    for txt in ax.texts: txt.set_visible(False)
    ax.set_title("")
    plt.savefig(path / "density_final_state_no_label.png", dpi=300)
    plt.close()

# _five_round_continuation_hook: old live workers retain max_steps=2 in memory.
# At their native report boundary, finish remaining epochs using native restore.
# The native report function and trajectory writer are left unchanged.
_native_generate_report_and_plots = generate_report_and_plots

def generate_report_and_plots(exp_results_list, config, output_file="final_report.md"):
    if int(config['simulation']['max_steps']) < 5:
        import importlib.util
        base = Path(__file__).resolve().parents[4]
        spec = importlib.util.spec_from_file_location("supplement_five_round_bridge", base / "work/main_supplement_runner.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        for rec in exp_results_list:
            folder = Path(rec['path'])
            model = folder.parent.name
            seed = int(rec['seed'])
            condition = "with_bbs" if folder.name.startswith("with_bbs") else "no_bbs"
            idx = next(i for i, task in enumerate(bridge.PLAN['tasks']) if task['model'] == model and task['seed'] == seed and task['condition'] == condition)
            bridge.worker(idx)
            state = json.loads((folder / "simulation_state.json").read_text())
            rec['convergence_step'] = state['convergence_step']
    return _native_generate_report_and_plots(exp_results_list, config, output_file)
