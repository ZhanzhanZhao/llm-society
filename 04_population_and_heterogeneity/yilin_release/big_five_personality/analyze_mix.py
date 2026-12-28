"""Mixed-model societies: one row per pairing and altruist share, in the advisor's table convention.

Runs with failed decisions are left out of the averages; their failed-decision count is still shown.
Runs with the identity note (suffix _id) get their own table and a side-by-side comparison.
"""
import glob
import json
import os
from statistics import mean

from analyze_group import OUT, analyze_run
from build_states import u
from excess_choice import run_excess

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = ("seed42", "seed43", "seed44")
SHARES = (20, 40, 60, 80)


def group_stats(run_dir, key):
    """Per-run outcome plus, for each agent group (value of `key` in agents_init.json), costly-altruism
    excess and mean final payoff."""
    st = json.load(open(os.path.join(run_dir, "simulation_state.json")))
    a = analyze_run(run_dir)
    out = dict(failed=st.get("n_failed_decisions", 0) or 0, steps=st.get("last_completed_step", 0) + 1,
               poa=a["poa"], altruistic=run_excess(run_dir)["altruistic"], groups={})
    members = {}
    for ag in json.load(open(os.path.join(run_dir, "agents_init.json"), encoding="utf-8")):
        members.setdefault(ag.get(key) or "none", set()).add(ag["agent_id"])
    where = {}
    for f in glob.glob(os.path.join(run_dir, "trajectories", "R*.json")):
        t = json.load(open(f, encoding="utf-8"))
        where[t["agent_profile"]["agent_id"]] = int(max(t["migration_history"], key=lambda r: r["step"])["to_block"])
    for g, ids in members.items():
        out["groups"][g] = dict(n=len(ids), altruistic=run_excess(run_dir, ids)["altruistic"],
                                payoff=mean(u(a["final"][where[i]] / a["H"]) for i in ids))
    return out


def load(model_dir, name, key):
    """Finished runs of one cell over the three seeds -> (valid runs, total failed decisions)."""
    runs, failed = [], 0
    for seed in SEEDS:
        d = os.path.join(OUT, seed, model_dir, name)
        if os.path.exists(os.path.join(d, "simulation_state.json")):
            r = group_stats(d, key)
            failed += r["failed"]
            if not r["failed"]:
                runs.append(r)
    return runs, failed


def baseline(model, name="no_bbs_var0.7_none"):
    """Single-model reference cell (seeds 42-44): raw runs on disk, else the cached summaries."""
    rows = []
    cp = os.path.join(ROOT, "results", "run_summaries.json")
    cache = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
    for seed in SEEDS:
        d = os.path.join(OUT, seed, model, name)
        if os.path.exists(os.path.join(d, "simulation_state.json")):
            st = json.load(open(os.path.join(d, "simulation_state.json")))
            if not st.get("n_failed_decisions"):
                rows.append(dict(poa=analyze_run(d)["poa"], altruistic=run_excess(d)["altruistic"]))
        elif f"{seed}/{model}/{name}" in cache and not cache[f"{seed}/{model}/{name}"]["n_failed"]:
            rows.append(cache[f"{seed}/{model}/{name}"]["row"])
    return rows


def avg(xs, f="{:.3f}"):
    xs = [x for x in xs if x is not None]
    return f.format(mean(xs)) if xs else "–"


def n_opt(runs):
    return sum(abs(r["poa"] - 1) < 1e-9 for r in runs)


def pairs():
    names = {os.path.basename(p) for p in glob.glob(os.path.join(OUT, "seed*", "mix__*"))}
    return sorted(tuple(n[len("mix__"):].split("__")) for n in names)


HEAD = ("| pairing (egoist + altruist) | altruist share | seeds | PoA | PoA=1 | costly altruism (pp) | "
        "egoist model (pp) | altruist model (pp) | egoist payoff | altruist payoff | failed decisions |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|")


def ref_row(label, share, rows):
    return (f"| {label} | {share} | {len(rows)} | {avg([r['poa'] for r in rows])} | {n_opt(rows)} | "
            f"{avg([r['altruistic'] for r in rows], '{:+.1f}')} | | | | | |")


def table(suffix):
    lines, cells = [HEAD], {}
    for ego, alt in pairs():
        label = f"{ego} + {alt}"
        if not suffix:
            lines.append(ref_row(label, "0% (pure)", baseline(ego)))
        for p in SHARES:
            runs, failed = load(f"mix__{ego}__{alt}", f"no_bbs_var0.7_alt{p}{suffix}", "model")
            cells[(ego, alt, p)] = runs
            if not runs and not failed:
                continue
            g = lambda m, k, f: avg([r["groups"][m][k] for r in runs], f)  # noqa: E731
            lines.append(f"| {label} | {p}% | {len(runs)} | {avg([r['poa'] for r in runs])} | {n_opt(runs)} | "
                         f"{avg([r['altruistic'] for r in runs], '{:+.1f}')} | {g(ego, 'altruistic', '{:+.1f}')} | "
                         f"{g(alt, 'altruistic', '{:+.1f}')} | {g(ego, 'payoff', '{:.3f}')} | "
                         f"{g(alt, 'payoff', '{:.3f}')} | {failed} |")
        if not suffix:
            lines.append(ref_row(label, "100% (pure)", baseline(alt)))
    return lines, cells


def main():
    plain, c0 = table("")
    ident, c1 = table("_id")
    L = ["# Mixed-model societies (N=225, no board, seeds 42-44)\n", "## 1. No identity note\n"] + plain
    if any(c1.values()):
        L += ["\n## 2. With identity note\n"] + ident
        L += ["\n## 3. Identity note, side by side\n",
              "| pairing (egoist + altruist) | altruist share | seeds (plain / note) | PoA plain | PoA note | PoA=1 plain | "
              "PoA=1 note | costly altruism plain (pp) | costly altruism note (pp) |", "|---|---|---|---|---|---|---|---|---|"]
        for (ego, alt, p), b in sorted(c1.items()):
            a = c0.get((ego, alt, p), [])
            if a or b:
                L.append(f"| {ego} + {alt} | {p}% | {len(a)} / {len(b)} | {avg([r['poa'] for r in a])} | "
                         f"{avg([r['poa'] for r in b])} | {n_opt(a)} | {n_opt(b)} | "
                         f"{avg([r['altruistic'] for r in a], '{:+.1f}')} | {avg([r['altruistic'] for r in b], '{:+.1f}')} |")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "results", "mix_summary.md"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
