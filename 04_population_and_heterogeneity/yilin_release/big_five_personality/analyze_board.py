"""Message board: human sessions (N = 99) and the advisor's LLM runs (N = 225) with and without the board.

Per run: final PoA, empty-block events and refills, costly moves into below-half blocks, move types, and the fitted
alpha, beta (first round and all decisions). Reads Data/ read-only; writes results/board_runs.json and board_summary.json.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from build_states import collective, scenarios
from estimate_alpha import fit

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(ROOT), "Data")
EPS = 1e-9


def u(r):
    return 2 * r if r <= 0.5 else 1.5 - r


def human_runs():
    out = []
    for f, board in (("无留言板.csv", False), ("有留言板.csv", True)):
        d = pd.read_csv(os.path.join(ROOT, "..", "..", "..", "03_reference_populations", "human", "data", f))
        resets = d.index[d.student_id == "SYSTEM_RESET"].tolist()
        for i, r in enumerate(resets):
            s = d.iloc[r + 1:(resets[i + 1] if i + 1 < len(resets) else len(d))]
            init = [int(x) for x in d.iloc[r].occupied.strip("[]").replace(",", " ").split()]
            decs = [dict(pops=[int(x) for x in row.occupied.strip("[]").split()], cur=int(row.from_idx), to=int(row.to_idx),
                         step=int(row.turn)) for row in s.itertuples()]
            last = list(decs[-1]["pops"])
            last[decs[-1]["cur"]] -= 1
            last[decs[-1]["to"]] += 1
            out.append(dict(group="Human", board=board, run=("random" if i == 0 else "var0.7"), cap=22, init=init,
                            final=last, decs=decs))
    return out


LLM_SETS = {"claude-sonnet-4-6": ["claude-sonnet-4-6_o3-mini_9_seeds/seed*/claude-sonnet-4-6", "8_model/claude-sonnet-4-6"],
            "o3-mini": ["claude-sonnet-4-6_o3-mini_9_seeds/seed*/o3-mini", "8_model/o3-mini"],
            "gemini-2.5-pro": ["deepseek-reasoner_gemini2.5-pro_7_seeds/seed*/gemini-2.5-pro", "8_model/gemini-2.5-pro"],
            "deepseek-reasoner": ["deepseek-reasoner_gemini2.5-pro_7_seeds/seed*/deepseek-reasoner", "8_model/deepseek-reasoner"],
            "glm-4.7": ["GLM-4.7/seed*/glm-4.7"],
            "qwen3-8b": ["Qwen3-8B_5_seeds_*/seed*/qwen3-8b", "8_model/qwen3-8b"],
            "qwen3-32b": ["8_model/qwen3-32b"]}


def llm_runs():
    out = []
    for model, pats in LLM_SETS.items():
        for p in pats:
            for base in sorted(glob.glob(os.path.join(DATA, "experiment_data_23", p))):
                for board in (False, True):
                    rd = os.path.join(base, ("with" if board else "no") + "_bbs_var0.7")
                    fs = glob.glob(os.path.join(rd, "trajectories", "R*.json"))
                    if not fs:
                        continue
                    decs, last = [], {}
                    for f in fs:
                        h = json.load(open(f, encoding="utf-8"))["migration_history"]
                        for r in h:
                            oc = r["context"]["options_considered"]
                            decs.append(dict(pops=[int(oc[str(b)]["population"]) for b in range(9)], cur=int(r["from_block"]),
                                             to=int(r["to_block"]), step=int(r["step"])))
                        last[f] = int(h[-1]["to_block"])
                    final = np.bincount(list(last.values()), minlength=9).tolist()
                    out.append(dict(group=model, board=board, run=os.path.relpath(base, DATA), cap=50, final=final, decs=decs))
    return out


def metrics(run):
    cap, decs = run["cap"], run["decs"]
    n = sum(run["final"])
    m = defaultdict(int)
    for d in decs:
        p, c, t = d["pops"], d["cur"], d["to"]
        if c == t:
            continue
        sc = scenarios(p, c, cap)[t]
        ds, dc = sc["d_self"], sc["d_collective"]
        m["moves"] += 1
        m["emptied"] += p[c] == 1
        m["entered_empty"] += p[t] == 0
        if 2 * p[t] < cap:
            m["fill"] += 1
            m["fill_costly"] += ds < -EPS
        k = ("win_win" if ds > EPS and dc > EPS else "altruistic" if dc > EPS and ds < -EPS else
             "egoistic" if ds > EPS and dc < -EPS else "lose_lose" if ds < -EPS and dc < -EPS else "neutral")
        m[k] += 1
    final = run["final"]
    m.update(N=n, poa=sum(x * u(x / cap) for x in final) / n, final_empty=sum(x == 0 for x in final),
             min_block_final=min(final), decisions=len(decs))
    m["optimal"] = m["poa"] > 0.999
    return dict(m)


def fit_runs(runs, first_only):
    S, C, M, ST, Y = [], [], [], [], []
    for run in runs:
        for d in run["decs"]:
            if first_only and d["step"] != 0:
                continue
            sc = scenarios(d["pops"], d["cur"], run["cap"])
            mask = [b == d["cur"] or not sc[b]["full"] for b in range(9)]
            if not mask[d["to"]]:
                continue
            S.append([sc[b]["d_self"] for b in range(9)])
            C.append([sc[b]["d_collective"] for b in range(9)])
            M.append(mask)
            ST.append([b == d["cur"] for b in range(9)])
            Y.append(d["to"])
    data = tuple(np.array(x, dtype=float) for x in (S, C, M, ST)) + (np.array(Y, dtype=int),)
    return fit(data)


def main():
    runs = human_runs() + llm_runs()
    rows = [dict(group=r["group"], board=r["board"], run=r["run"], **metrics(r)) for r in runs]
    json.dump(rows, open(os.path.join(ROOT, "results", "board_runs.json"), "w"), indent=1)
    summ = {}
    for g in dict.fromkeys(r["group"] for r in runs):
        for b in (False, True):
            rs = [r for r in runs if r["group"] == g and r["board"] == b]
            ms = [x for x in rows if x["group"] == g and x["board"] == b]
            if not rs:
                continue
            key = f"{g}|{'board' if b else 'no_board'}"
            agg = {k: float(np.mean([x.get(k, 0) for x in ms])) for k in
                   ("poa", "optimal", "moves", "emptied", "entered_empty", "fill", "fill_costly", "final_empty",
                    "altruistic", "egoistic", "win_win", "lose_lose", "min_block_final")}
            agg["runs"] = len(ms)
            agg["runs_emptied"] = sum(x.get("emptied", 0) > 0 for x in ms)
            agg["fit_first"] = fit_runs(rs, True)
            agg["fit_all"] = fit_runs(rs, False)
            summ[key] = agg
            ff, fa = agg["fit_first"] or {}, agg["fit_all"] or {}
            print(f"{key:30s} runs={len(ms):2d} PoA={agg['poa']:.3f} opt={agg['optimal']:.2f} emptied_runs={agg['runs_emptied']} "
                  f"refill/run={agg['entered_empty']:.1f} final_empty={agg['final_empty']:.2f} moves={agg['moves']:.0f} "
                  f"costly_fill={agg['fill_costly']:.1f} alt={agg['altruistic']:.1f} ego={agg['egoistic']:.1f} "
                  f"a1={ff.get('alpha', float('nan')):.2f} b1={ff.get('beta', float('nan')):.1f} "
                  f"aAll={fa.get('alpha', float('nan')):.2f} bAll={fa.get('beta', float('nan')):.1f}")
    json.dump(summ, open(os.path.join(ROOT, "results", "board_summary.json"), "w"), indent=1)
    for r in runs[:4]:
        print(r["group"], r["board"], r["run"], "init", r["init"], "final", r["final"])


if __name__ == "__main__":
    main()
