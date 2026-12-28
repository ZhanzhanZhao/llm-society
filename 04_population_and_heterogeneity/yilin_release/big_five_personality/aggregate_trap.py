"""Merge trap_runs_*.json from both machines and summarise empty-block events per model and size."""
import collections
import glob
import json

ORDER = ["qwen3-8b", "gemini-2.5-pro", "deepseek-reasoner", "gpt-5.6-terra", "glm-4.7", "claude-opus-4-6", "o3-mini",
         "qwen3-32b", "gpt-5.6-luna", "claude-sonnet-4-6"]
rows = {}
for f in sorted(glob.glob("results/trap_runs_*.json")):
    for r in json.load(open(f)):
        m = "qwen3-8b" if r["model"].lower().startswith("qwen3-8b") else r["model"]
        k = (m, r["seed"], r["N"], r["blocks"])
        if k not in rows or r["source"] == "cuc":
            r["model"] = m
            rows[k] = r
g = collections.defaultdict(list)
for r in rows.values():
    if r["model"] in ORDER:
        g[(r["model"], r["N"])].append(r)
out = {}
for (m, N), rs in g.items():
    out.setdefault(m, {})[N] = dict(
        runs=len(rs), emptied_runs=sum(r["emptied"] > 0 for r in rs), empty_events=sum(r["emptied"] for r in rs),
        refilled=sum(r["refilled"] for r in rs), final_empty_runs=sum(r["final_empty"] > 0 for r in rs),
        optimal=sum(r["optimal"] for r in rs), empty_self_gain=sum(x > 0 for r in rs for x in r["empty_ds"]),
        empty_kinds=dict(collections.Counter(k for r in rs for k in r["empty_kinds"])),
        fill=sum(r["fill"] for r in rs), fill_costly=sum(r["fill_costly"] for r in rs),
        drain=sum(r["drain"] for r in rs), drain_gain=sum(r["drain_gain"] for r in rs))
json.dump(out, open("results/trap_summary.json", "w"), indent=1)
Ns = [8, 12, 18, 20, 45, 99, 225, 450]
print("emptied runs / runs   (refills / empty events)")
print(f"{'model':18s}" + "".join(f"{N:>13d}" for N in Ns))
for m in ORDER:
    print(f"{m:18s}" + "".join(f"{(str(d['emptied_runs'])+'/'+str(d['runs'])+' ('+str(d['refilled'])+'/'+str(d['empty_events'])+')') if (d:=out[m].get(N)) else '-':>13s}" for N in Ns))
print("\nN>=45 pooled: emptied runs, refills, costly fills per run, final-empty runs")
for m in ORDER:
    ds = [out[m][N] for N in (45, 99, 225, 450)]
    R = sum(d["runs"] for d in ds)
    print(f"{m:18s} emptied {sum(d['emptied_runs'] for d in ds):2d}/{R}  refills {sum(d['refilled'] for d in ds)}/{sum(d['empty_events'] for d in ds)}  "
          f"self-gain empties {sum(d['empty_self_gain'] for d in ds)}/{sum(d['empty_events'] for d in ds)}  costly fills/run {sum(d['fill_costly'] for d in ds)/R:5.1f}  fills/run {sum(d['fill'] for d in ds)/R:5.1f}  final-empty {sum(d['final_empty_runs'] for d in ds)}/{R}")
print("\nN=8 and 18 pooled")
for m in ORDER:
    ds = [out[m][N] for N in (8, 18)]
    print(f"{m:18s} emptied {sum(d['emptied_runs'] for d in ds):2d}/40  refills {sum(d['refilled'] for d in ds)}/{sum(d['empty_events'] for d in ds)}  final-empty {sum(d['final_empty_runs'] for d in ds)}/40")
