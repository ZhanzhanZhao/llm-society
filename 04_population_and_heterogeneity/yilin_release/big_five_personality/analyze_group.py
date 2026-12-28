"""Summarize group runs: macro outcomes, action composition, opportunity-conditional rates, cost sharing in mix."""
import glob
import json
import os
from collections import defaultdict
from statistics import mean, pstdev

from build_states import CAP, EPS, NB, scenarios, u

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "group")
ALTRU = {"Altruistic Sacrifice", "Costless Altruism"}
EGO = {"Selfish Gain", "Inadvertent Sabotage"}


def gini(pops):
    n, tot = len(pops), sum(pops)
    return sum(abs(a - b) for a in pops for b in pops) / (2 * n * tot)


def poa(pops, cap=CAP):
    return sum(p * u(p / cap) for p in pops) / sum(pops)


def capacity(rec):
    for v in rec["context"]["options_considered"].values():
        if v["density"] > 0:
            return int(round(v["population"] / v["density"]))
    return CAP


def analyze_run(run_dir):
    trajs = [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json"))]
    state = json.load(open(os.path.join(run_dir, "simulation_state.json")))
    final = [0] * NB
    init = [0] * NB
    per_label = defaultdict(lambda: dict(n=0, moves=0, altru=0, ego=0, winwin=0, loselose=0, a_opp=0, a_take=0,
                                          s_opp=0, s_take=0, final_u=[]))
    for t in trajs:
        hist = sorted(t["migration_history"], key=lambda r: r["step"])
        lab = t["agent_profile"].get("persona_label") or "none"
        d = per_label[lab]
        d["n"] += 1
        init[int(hist[0]["from_block"])] += 1
        final[int(hist[-1]["to_block"])] += 1
        for r in hist:
            pops = [int(r["context"]["options_considered"][str(b)]["population"]) for b in range(NB)]
            cur = int(r["from_block"])
            sc = scenarios(pops, cur, capacity(r))
            feas = [v for b, v in sc.items() if b != cur and not v["full"]]
            has_a = any(v["d_self"] < -EPS and v["d_collective"] > EPS for v in feas)
            has_s = any(v["d_self"] > EPS and v["d_collective"] < -EPS for v in feas)
            at = r["action_type"]
            moved = r["decision"] == "move"
            d["moves"] += moved
            d["altru"] += at in ALTRU
            d["ego"] += at in EGO
            d["winwin"] += at == "Win-Win"
            d["loselose"] += at == "Lose-Lose"
            if has_a:
                d["a_opp"] += 1
                d["a_take"] += at == "Altruistic Sacrifice"
            if has_s:
                d["s_opp"] += 1
                d["s_take"] += at == "Selfish Gain"
    H = capacity(trajs[0]["migration_history"][0])
    dens = {b: final[b] / H for b in range(NB)}
    init_path = os.path.join(run_dir, "agents_init.json")
    big5 = {a["agent_id"]: a.get("big_five") for a in json.load(open(init_path, encoding="utf-8"))} \
        if os.path.exists(init_path) else {}
    agents = []
    for t in trajs:
        lab = t["agent_profile"].get("persona_label") or "none"
        hist = t["migration_history"]
        last = max(hist, key=lambda r: r["step"])
        fu = u(dens[int(last["to_block"])])
        per_label[lab]["final_u"].append(fu)
        aid = t["agent_profile"]["agent_id"]
        agents.append(dict(agent_id=aid, label=lab, big_five=big5.get(aid), final_u=fu,
                           altru=sum(r["action_type"] in ALTRU for r in hist),
                           selfish=sum(r["action_type"] == "Selfish Gain" for r in hist),
                           ego=sum(r["action_type"] in EGO for r in hist)))
    tot = defaultdict(int)
    for d in per_label.values():
        for k in ("moves", "altru", "ego", "winwin", "loselose", "a_opp", "a_take", "s_opp", "s_take"):
            tot[k] += d[k]
    return dict(conv=state.get("convergence_step"), steps=state.get("last_completed_step"),
                failed=state.get("n_failed_decisions", 0), poa=poa(final, H), gini=gini(final), H=H,
                poa0=poa(init, H), gini0=gini(init), final=final, tot=dict(tot), agents=agents,
                labels={k: {**v, "final_u": mean(v["final_u"])} for k, v in per_label.items()})


def fmt_rate(a, b):
    return f"{a / b:.0%} ({a}/{b})" if b else "–"


def main():
    runs = defaultdict(list)
    for sp in glob.glob(os.path.join(OUT, "seed*", "*", "*", "simulation_state.json")):
        run_dir = os.path.dirname(sp)
        seed = run_dir.split(os.sep)[-3]
        model = run_dir.split(os.sep)[-2]
        cond = os.path.basename(run_dir).replace("no_bbs_var0.7_", "")
        runs[(model, cond)].append((seed, analyze_run(run_dir)))

    lines = ["# Group test summary\n", "| model | condition | seeds | PoA | G_pop | conv. step | moves | altruistic | "
             "win-win | egoistic | lose-lose | P(sacrifice given chance) | P(selfish gain given chance) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ["none", "A-mid_text", "A-high_text", "A-low_text", "A-mix_text"]
    for (model, cond), rs in sorted(runs.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1])
                                                                     if kv[0][1] in order else 99, kv[0][1])):
        P = [r["poa"] for _, r in rs]
        G = [r["gini"] for _, r in rs]
        T = defaultdict(int)
        for _, r in rs:
            for k, v in r["tot"].items():
                T[k] += v
        sd = (lambda xs: f" ± {pstdev(xs):.3f}" if len(xs) > 1 else "")
        lines.append(f"| {model} | {cond} | {len(rs)} | {mean(P):.3f}{sd(P)} | {mean(G):.3f}{sd(G)} | "
                     f"{', '.join(str(r['conv']) for _, r in rs)} | {T['moves']} | {T['altru']} | {T['winwin']} | "
                     f"{T['ego']} | {T['loselose']} | {fmt_rate(T['a_take'], T['a_opp'])} | "
                     f"{fmt_rate(T['s_take'], T['s_opp'])} |")
    lines.append("\n## Mixed societies: who bears the altruistic cost\n")
    lines.append("| model | seed | type | agents | altruistic acts | share of all altruistic acts | "
                 "P(sacrifice given chance) | P(selfish gain given chance) | mean final utility |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for (model, cond), rs in sorted(runs.items()):
        if "mix" not in cond:
            continue
        for seed, r in rs:
            total_alt = sum(v["altru"] for v in r["labels"].values()) or 1
            for lab in ("high", "low"):
                v = r["labels"].get(lab)
                if v:
                    lines.append(f"| {model} | {seed} | {lab} | {v['n']} | {v['altru']} | {v['altru'] / total_alt:.0%} | "
                                 f"{fmt_rate(v['a_take'], v['a_opp'])} | {fmt_rate(v['s_take'], v['s_opp'])} | "
                                 f"{v['final_u']:.3f} |")
    lines.append("\n## Per-run detail\n")
    for (model, cond), rs in sorted(runs.items()):
        for seed, r in rs:
            lines.append(f"- {model} {cond} {seed}: PoA {r['poa0']:.3f} -> {r['poa']:.3f}, G_pop {r['gini0']:.3f} -> "
                         f"{r['gini']:.3f}, final pops {r['final']}, conv step {r['conv']}, failed decisions {r['failed']}")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ROOT, "results", "group_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
