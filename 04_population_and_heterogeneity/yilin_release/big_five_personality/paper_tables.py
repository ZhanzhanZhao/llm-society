"""Merge paper_metrics_*.json and aggregate per experiment cell (mean and SD across runs) -> results/paper_tables.json"""
import json
import os
import re
from collections import defaultdict
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
SIZE_TAG = {"none_B4H2": 4, "none_B9H2": 9, "none_B4H4": 8, "none_B4H6": 12, "none_B9H4": 18, "none_B4H10": 20,
            "none_H10": 45, "none_H22": 99, "none": 225, "none_H100": 450}
PERSONA = {"A5_text": "somewhat", "A55_text": "quite", "A6_text": "very", "O5_text": "somewhat", "O55_text": "quite",
           "O6_text": "very"}


def load():
    rows = {}
    for host in ("mini", "macbook"):  # macbook overrides duplicates
        for r in json.load(open(os.path.join(RES, f"paper_metrics_{host}.json"))):
            m = "qwen3-8b" if r["model"].lower().startswith("qwen3-8b") else r["model"]
            r["model"] = m
            cond = r["name"].replace("no_bbs_var0.7_", "")
            if m == "qwen3-8b" and cond in ("none", "none_H10", "none_H22", "none_H100") and r["source"] != "cuc_check":
                continue  # N >= 45 Qwen3-8B series comes from the local deployment
            rows[(r["source"] == "cuc_check", m, r["seed"], cond)] = r
    return list(rows.values())


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return dict(mean=mean(v), sd=stdev(v) if len(v) > 1 else 0.0, n=len(v))


def cell(rs, group="all"):
    g = [r["groups"].get(group) for r in rs]
    g = [x for x in g if x]
    return dict(runs=len(rs), R=ms([r["R"] for r in rs]), poa=ms([r["poa"] for r in rs]), gini=ms([r["gini"] for r in rs]),
                optimal=sum(r["poa"] > 0.999 for r in rs),
                bias={k: ms([x["bias"][k] for x in g]) for k in ("altruistic", "win_win", "egoistic", "lose_lose")},
                alpha=ms([x["fit"]["alpha"] if x["fit"] else None for x in g]),
                gamma=ms([x["fit"]["gamma"] if x["fit"] else None for x in g]),
                beta=ms([x["fit"]["beta"] if x["fit"] else None for x in g]))


def main():
    rows = load()
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["name"].replace("no_bbs_var0.7_", ""))].append(r)
    out = dict(size={}, persona={}, share={}, mix={})
    for (m, cond), rs in by.items():
        if cond in SIZE_TAG and not m.startswith("mix__"):
            out["size"].setdefault(m, {})[SIZE_TAG[cond]] = cell(rs)
        if cond == "none" or cond in PERSONA:
            out["persona"].setdefault(m, {})["none" if cond == "none" else PERSONA[cond]] = cell(rs)
        mm = re.match(r"(A55|A6|O55|O6)_text_p(\d+)$", cond)
        if mm:
            d = cell(rs)
            labels = {k for r in rs for k in r["groups"] if k.startswith("persona_label=")}
            d["sub"] = {k.split("=", 1)[1]: cell(rs, k) for k in labels}
            out["share"].setdefault(m, {})[f"{PERSONA[mm.group(1) + '_text']}_p{mm.group(2)}"] = d
        mx = re.match(r"alt(\d+)(_id)?$", cond)
        if m.startswith("mix__") and mx:
            d = cell(rs)
            labels = {k for r in rs for k in r["groups"] if k.startswith("model=")}
            d["sub"] = {k.split("=", 1)[1]: cell(rs, k) for k in labels}
            out["mix"].setdefault(m, {})[cond] = d
    json.dump(out, open(os.path.join(RES, "paper_tables.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for m, d in sorted(o["size"].items()):
        print(f"{m:20s}", " ".join(f"{N}:{d[N]['R']['mean']:.3f}({d[N]['optimal']}/{d[N]['runs']})" for N in sorted(d)))
