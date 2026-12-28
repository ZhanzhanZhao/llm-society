"""Reconstruct Supplementary Fig. S6B and C from the Qwen3-8B intervention records.

Run python3 reproduce.py to replay all 12 recorded runs or add --from-csv to
plot from the included decision-level observations. Neither mode queries a model.
"""
import argparse
import csv
import json
import math
import random
import tarfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ARCHIVE = BASE / "neuron_server/upstream_release/paper_neuron_experiments.tar.gz"
SOCIAL = Path("paper_neuron_experiments/results/social")
CONDITION = "Qwen/Qwen3-8B/with_bbs_var0.7"
SRCS = {
    512: SOCIAL / "paper_illustration/Experiments_20260706_045304_prompt_calc" / CONDITION,
    42: SOCIAL / "archived_qwen3_series" / CONDITION,
    43: SOCIAL / "latest_multiseed/Experiments_20260725_031512_prompt_calc" / CONDITION / "seed_43",
}
SCENARIOS = {512: "July_06", 42: "Earlier", 43: "July_25"}
SEEDS = list(SRCS)
N = 225
B = 9
H = 50
U_OPT = float(N)
U_SELF = U_OPT / (1 + math.sqrt(1 / 3))


def total(p):
    assert len(p) == B and sum(p) == N and all(0 <= v <= H for v in p)
    return sum(v * (2 * v if v <= 25 else 75 - v) for v in p) / 50


def recovery(u):
    return (u - U_SELF) / (U_OPT - U_SELF)


def measure(lam, k, p):
    u = total(p)
    g = sum(abs(a - b) for a in p for b in p) / (2 * B * N)
    return dict(
        multiplier=lam,
        decision=k,
        U=u,
        R=recovery(u),
        G_pop=g,
        **{"n_" + str(i): n for i, n in enumerate(p)},
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


METRICS = ("R", "G_pop")
LAM = range(4)


def read(out):
    """Replay the actual decision order and verify all 9 block counts before each choice."""
    filemap = {}
    targets = {
        f"{path.as_posix()}/alpha_{lam}/": (seed, lam) for seed, path in SRCS.items() for lam in LAM
    }
    with tarfile.open(ARCHIVE, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or "with_bbs_var0.7" not in member.name:
                continue
            for key, (seed, lam) in targets.items():
                if member.name.startswith(key):
                    name = member.name[len(key) :]
                    if (
                        name == "simulation_state.json"
                        or name.startswith("trajectories/R")
                        and name.endswith(".json")
                    ):
                        filemap[seed, lam, name] = json.loads(tar.extractfile(member).read())
                    break
    assert len(filemap) == 12 * 226, len(filemap)
    runs, raw, final = {}, [], []
    initial = None
    for seed, root in SRCS.items():
        for lam in LAM:
            folder = root / f"alpha_{lam}"
            state = filemap[seed, lam, "simulation_state.json"]
            hist = [
                filemap[seed, lam, f"trajectories/R{i}.json"]["migration_history"] for i in range(N)
            ]
            (nr,) = {len(h) for h in hist}
            who = [int(h[0]["from_block"]) for h in hist]
            if initial is None:
                initial = who.copy()
            assert who == initial
            p = [who.count(q) for q in range(9)]
            assert p == [26, 18, 28, 39, 16, 16, 39, 30, 13]
            sample = [dict(seed=seed, **measure(lam, 0, p))]
            for rnd in range(nr):
                order = list(range(N))
                random.Random(seed + rnd).shuffle(order)
                for i in order:
                    m = hist[i][rnd]
                    assert "message_board_snapshot" in m["context"]
                    assert int(m["step"]) == rnd and int(m["from_block"]) == who[i]
                    assert [
                        int(m["context"]["options_considered"][str(q)]["population"])
                        for q in range(9)
                    ] == p
                    p[who[i]] -= 1
                    who[i] = int(m["to_block"])
                    p[who[i]] += 1
                    sample.append(dict(seed=seed, **measure(lam, len(sample), p)))
            last = sample[-1]
            assert nr in range(1, 6)
            if state["stop_reason"] == "non_move_convergence":
                assert seed == 43 and state["convergence_step"] + 3 == nr
                assert all(
                    sum(x[k]["to_block"] == x[k]["from_block"] for x in hist) >= 0.9 * N
                    for k in range(nr - 3, nr)
                )
            elif state["stop_reason"] == "uniform_density":
                assert seed in (42, 512) and p == [25] * 9
            else:
                assert state["stop_reason"] == "max_steps" and nr == 5
            runs[seed, lam] = np.array([[r[k] for k in METRICS] for r in sample])
            raw.extend(sample)
            final.append(
                dict(
                    series=SCENARIOS[seed],
                    stop=state["stop_reason"],
                    **last,
                    tar_member=folder.as_posix(),
                )
            )
    assert len(runs) == 12 and min(map(len, runs.values())) == 226
    write(out / "observed_trajectories.csv", raw)
    write(out / "run_endpoints.csv", final)
    return runs


def saved():
    rr = {(s, l): [] for s in SEEDS for l in LAM}
    with (HERE / "observed_trajectories.csv").open() as file:
        for row in csv.DictReader(file):
            sample = rr[int(row["seed"]), int(row["multiplier"])]
            assert len(sample) == int(row["decision"])
            sample.append([float(row[k]) for k in METRICS])
    return {key: np.array(v) for key, v in rr.items()}


def first_round_sem(runs, out):
    """Include decision zero, 225 post-decision states and the endpoint of each run."""
    full, rows = {}, []
    for lam in LAM:
        series = [runs[s, lam] for s in SEEDS]
        assert len(series) == 3 and all(len(r) >= N + 1 for r in series)
        data = np.stack([np.vstack((r[: N + 1], r[-1])) for r in series])
        means = data.mean(axis=0)
        sem = data.std(axis=0, ddof=1) / np.sqrt(len(series))
        full[lam] = means, sem, data
        for i, (mean, err) in enumerate(zip(means, sem)):
            rows.append(
                dict(
                    multiplier=lam,
                    decision=i if i <= N else "endpoint",
                    n_seeds=len(series),
                    R_mean=mean[0],
                    R_sem=err[0],
                    G_pop_mean=mean[1],
                    G_pop_sem=err[1],
                )
            )
    write(out / "first_round_and_endpoints_sem.csv", rows)
    return full


def draw(full, out):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt, ticker
    from matplotlib.lines import Line2D

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.edgecolor": "#576674",
            "axes.linewidth": 0.9,
            "mathtext.fontset": "dejavusans",
            "xtick.color": "#344454",
            "ytick.color": "#344454",
            "axes.labelcolor": "#182631",
            "text.color": "#182631",
            "path.simplify": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "xtick.labelsize": 10.6,
            "ytick.labelsize": 10.6,
            "savefig.facecolor": "white",
        }
    )
    colors = ["#0072B2", "#525D6D", "#D77F00", "#009978"]
    ink = "#182631"
    note = "#46596A"

    def leg(fig, y=0.988):
        handles = [
            Line2D([0], [0], color=c, lw=2.8, label=rf"$\lambda = {l}$")
            for l, c in enumerate(colors)
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.52, y),
            fontsize=14.5,
            columnspacing=2.3,
            handlelength=2.4,
            handletextpad=0.65,
        )

    def axis(ax, j, end=False):
        main = "Recovery ratio $R$" if j == 0 else r"Population Gini $G_{\mathrm{pop}}$"
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(*((0.28, 1.128) if j == 0 else (-0.064, 0.27)))
        ax.set_yticks(np.arange(0.30, 1.01, 0.10) if j == 0 else np.arange(0.0, 0.251, 0.05))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.tick_params(length=3.4, width=0.8, pad=4)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y" if end else "both", color="#D6DFE4", lw=0.76, ls=(0, (2.5, 2.5)))
        ax.axhline(1 if j == 0 else 0, color="#93A3AF", lw=0.95, ls=(0, (4, 3)))
        if end:
            ax.tick_params(axis="y", labelleft=False, left=False)
            ax.spines.left.set_visible(False)
            ax.set_xticks(list(LAM))
            ax.set_xlabel(r"Multiplier $\lambda$", labelpad=8)
            ax.set_title("Final state", pad=7, weight="bold", fontsize=11.6)
            ax.set_facecolor("#F4F7F9")
            ax.set_xlim(-0.65, 3.65)
        else:
            ax.set_ylabel(main, labelpad=8)
            ax.set_xlim(-2, 228)
            ax.set_xticks([0, 45, 90, 135, 180, 225])
            ax.set_xlabel("Decisions in the first round", labelpad=8)

    def header(ax, letter):
        ax.text(
            -0.016,
            1.025,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            size=16,
            weight="bold",
        )

    def band(ax, j):
        x = np.arange(N + 1)
        for lam in [1, 2, 0, 3]:
            mean, sem, _ = full[lam]
            y, err = mean[:-1, j], sem[:-1, j]
            ax.fill_between(x, y - err, y + err, facecolor=colors[lam], lw=0, alpha=0.165, zorder=2)
        for lam in [1, 2, 0, 3]:
            y = full[lam][0][:-1, j]
            col = colors[lam]
            ax.plot(x, y, lw=1.76, c=col, zorder=3, solid_capstyle="round")
            ax.scatter(N, y[-1], s=33, fc=col, edgecolors="white", lw=0.85, zorder=6)

    def bottom(fig, s1, s2):
        fig.text(0.52, 0.087, s1, ha="center", size=11.1, color=ink)
        fig.text(0.52, 0.036, s2, ha="center", size=10.6, color=note)

    def common():
        fig = plt.figure(figsize=(13.8, 5.85))
        grid = fig.add_gridspec(1, 2, left=0.073, right=0.984, top=0.82, bottom=0.252, wspace=0.27)
        leg(fig)
        for j in [0, 1]:
            g = grid[j].subgridspec(1, 2, width_ratios=(3.52, 1.12), wspace=0.065)
            ax = fig.add_subplot(g[0])
            axis(ax, j)
            header(ax, "BC"[j])
            band(ax, j)
            right = fig.add_subplot(g[1])
            axis(right, j, end=True)
            for lam, c in enumerate(colors):
                mean, spread, _ = full[lam]
                right.errorbar(
                    lam,
                    mean[-1, j],
                    yerr=spread[-1, j],
                    color=c,
                    lw=1.7,
                    fmt="none",
                    capthick=1.6,
                    capsize=4.4,
                    zorder=4,
                )
                right.scatter(lam, mean[-1, j], s=52, fc=c, ec="white", lw=0.95, zorder=5)
        bottom(
            fig,
            "Lines and filled circles show means across seeds 512, 42 and 43. Shading and error bars show ±1 SEM.",
            "All runs had a five-round limit. Early stopping required optimal recovery for seeds 512 and 42, or three stable rounds for seed 43.",
        )
        return fig

    fig = common()
    fig.savefig(
        out / "intervention_three_seeds_SEM.pdf",
        metadata={
            "Title": "Qwen3-8B interventions across three seeds, mean and SEM",
            "CreationDate": None,
        },
    )
    fig.savefig(out / "first_round_and_endpoints_sem.png", dpi=240)
    plt.close(fig)


def reproduce(out, from_csv=False):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    runs = saved() if from_csv else read(out)
    assert len(runs) == 12 and sum(len(x) - 1 for x in runs.values()) == 9900
    full = first_round_sem(runs, out)
    ends = []
    for lam, (means, errors, data) in full.items():
        ends.append(
            dict(
                multiplier=lam,
                n=len(SEEDS),
                n_optimal=int(np.sum(data[:, -1, 0] == 1)),
                R_mean=means[-1, 0],
                R_sem=errors[-1, 0],
                G_pop_mean=means[-1, 1],
                G_pop_sem=errors[-1, 1],
            )
        )
    assert [r["n_optimal"] for r in ends] == [2, 0, 0, 3]
    write(out / "endpoints_mean_sem.csv", ends)
    draw(full, out)
    print(f"Verified 12 runs, 9900 decisions and 4 endpoint means. Wrote Fig. S6B and C to {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--from-csv",
        action="store_true",
        help="Use local observations without the release tarball.",
    )
    cli.add_argument("--out", type=Path, default=HERE / "reproduced")
    opts = cli.parse_args()
    reproduce(opts.out, opts.from_csv)
