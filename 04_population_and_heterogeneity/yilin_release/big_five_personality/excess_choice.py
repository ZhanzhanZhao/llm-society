"""Excess choice (pp) in the advisor's table convention, computed on our group runs.

For each decision: destinations = feasible (not full) moves with nonzero dSelf and nonzero dSys (tol 1e-9), plus stay.
Decisions that selected a zero-change move are dropped. For a category K available at a decision:
  observed = 1 if the chosen move is in K;  uniform = |K destinations| / (|strict nonzero destinations| + 1).
Excess(K) = 100 * (mean observed - mean uniform) over decisions where K is available; per run, then seed mean ± SD.
Altruistic = costly sacrifice (dSelf<0, dSys>0); Egoistic = strict selfish gain (dSelf>0, dSys<0).
"""
import glob
import json
import os
from collections import defaultdict
from statistics import mean, stdev

from analyze_group import capacity
from build_states import EPS, NB, scenarios

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "group")
CATS = {
    "altruistic": lambda s, c: s < -EPS and c > EPS,
    "win_win": lambda s, c: s > EPS and c > EPS,
    "egoistic": lambda s, c: s > EPS and c < -EPS,
    "lose_lose": lambda s, c: s < -EPS and c < -EPS,
}


def run_excess(run_dir, agents=None):
    """agents: optional set of agent ids; only their decisions are counted."""
    acc = {k: [0, 0.0, 0] for k in CATS}  # observed sum, uniform sum, n decisions
    for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json")):
        if agents is not None and os.path.basename(f)[:-5] not in agents:
            continue
        for r in json.load(open(f, encoding="utf-8"))["migration_history"]:
            pops = [int(r["context"]["options_considered"][str(b)]["population"]) for b in range(NB)]
            cur = int(r["from_block"])
            sc = scenarios(pops, cur, capacity(r))
            strict = {b: v for b, v in sc.items() if b != cur and not v["full"]
                      and abs(v["d_self"]) > EPS and abs(v["d_collective"]) > EPS}
            to = int(r["to_block"])
            if to != cur and to not in strict:
                continue
            for k, pred in CATS.items():
                ks = [b for b, v in strict.items() if pred(v["d_self"], v["d_collective"])]
                if ks:
                    acc[k][0] += to in ks
                    acc[k][1] += len(ks) / (len(strict) + 1)
                    acc[k][2] += 1
    return {k: (100 * (o - u) / n if n else None) for k, (o, u, n) in acc.items()}


def main():
    res = defaultdict(list)
    for sp in sorted(glob.glob(os.path.join(OUT, "seed*", "*", "*", "simulation_state.json"))):
        d = os.path.dirname(sp)
        _, model, name = d.split(os.sep)[-3:]
        res[(model, name)].append(run_excess(d))
    lines = ["| model | condition | n | altruistic | win-win | egoistic | lose-lose |", "|---|---|---|---|---|---|---|"]
    for (model, name), rs in sorted(res.items()):
        cells = []
        for k in CATS:
            xs = [r[k] for r in rs if r[k] is not None]
            cells.append(f"{mean(xs):+.2f} ± {stdev(xs):.2f}" if len(xs) > 1 else (f"{xs[0]:+.2f}" if xs else "–"))
        lines.append(f"| {model} | {name.replace('_var0.7', '')} | {len(rs)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ROOT, "results", "excess_choice.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
