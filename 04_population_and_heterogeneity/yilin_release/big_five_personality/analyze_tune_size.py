"""Tables for (1) tuned personas on Group-2 models and (2) society size, in the advisor's table convention."""
import glob
import os
from statistics import mean, stdev

from analyze_group import OUT, analyze_run
from excess_choice import run_excess

ROOT = os.path.dirname(os.path.abspath(__file__))
EXCLUDED = []  # runs dropped because some decisions failed and were coded as forced stays


def cell(model, name):
    rs = []
    on_disk = set()
    for d in sorted(glob.glob(os.path.join(OUT, "seed*", model, name))):
        if os.path.exists(os.path.join(d, "simulation_state.json")):
            on_disk.add(os.path.basename(os.path.dirname(os.path.dirname(d))))
            import json
            nf = json.load(open(os.path.join(d, "simulation_state.json"))).get("n_failed_decisions", 0)
            if nf:
                EXCLUDED.append((model, name, os.path.basename(os.path.dirname(os.path.dirname(d))), nf))
                continue
            a = analyze_run(d)
            rs.append(dict(poa=a["poa"], gini=a["gini"], N=sum(a["final"]), **run_excess(d)))
    # runs whose raw trajectories are not on this machine: use the cached per-run summary
    cp = os.path.join(ROOT, "results", "run_summaries.json")
    if os.path.exists(cp):
        import json
        for key, s in sorted(json.load(open(cp, encoding="utf-8")).items()):
            seed, m, n = key.split("/")
            if m == model and n == name and seed not in on_disk:
                if s["n_failed"]:
                    EXCLUDED.append((model, name, seed, s["n_failed"]))
                else:
                    rs.append(s["row"])
    return rs


def ms(xs, f="{:.3f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return f.format(mean(xs)) + (f" ± {f.format(stdev(xs))}" if len(xs) > 1 else "")


def row(label, rs, extra=""):
    return (f"| {label}{extra} | {len(rs)} | {ms([r['poa'] for r in rs])} | {ms([r['gini'] for r in rs])} | "
            f"{ms([r['altruistic'] for r in rs], '{:+.1f}')} | {ms([r['win_win'] for r in rs], '{:+.1f}')} | "
            f"{ms([r['egoistic'] for r in rs], '{:+.1f}')} |")


def main():
    head = "| {} | n | PoA | G_pop | Altruistic (pp) | Win-Win (pp) | Egoistic (pp) |\n|---|---|---|---|---|---|---|"
    L = ["# Group-2 tuning and society size\n", "## 1. Tuned personas (N=225, no board)\n", head.format("model / persona")]
    for model, conds in [("qwen3-32b", ["none", "O6_text", "OA6_text"]), ("o3-mini", ["none", "A5_text", "A6_text"]),
                         ("gpt-5.6-luna", ["none", "A5_text", "A6_text"])]:
        for c in conds:
            L.append(row(f"{model} {c.replace('_text', '')}", cell(model, f"no_bbs_var0.7_{c}")))
    L += ["\n## 2. Society size, no persona, no board\n", head.format("model / N")]
    for model in ("qwen3-8b", "qwen3-32b", "o3-mini", "gpt-5.6-luna"):
        for H, N in ((10, 45), (22, 99), (50, 225), (100, 450)):
            name = "no_bbs_var0.7_none" + ("" if H == 50 else f"_H{H}")
            L.append(row(f"{model} N={N}", cell(model, name)))
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "tune_size_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
