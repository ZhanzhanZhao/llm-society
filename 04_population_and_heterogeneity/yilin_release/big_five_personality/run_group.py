"""Small group test: 225-agent societies with different personality distributions on one trait.

Conditions (other four traits fixed at 3.5):
  none  paper prompt, no persona            mid   everyone 3.5
  high  everyone 6.0                         low   everyone 1.0
  mix   half 6.0, half 1.0 (mean 3.5), balanced over initial block x first-round order quintile
"""
import argparse
import json
import os
import random
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(ROOT, "sim")
sys.path.insert(0, SIM)
from capped_llm import PLATFORM, account_usage_usd  # noqa: E402
from personas import ABBR, MID, persona_text, scores_with  # noqa: E402
from src.simulation.engine import SchellingSimulation  # noqa: E402

LOW, HIGH = 1.0, 6.0
INIT = os.path.join(SIM, "agent_initialization", "citizens_var0.7.json")
OUT = os.path.join(ROOT, "results", "group")


def first_round_order(n, seed):
    ids = list(range(n))
    random.Random(seed + 0).shuffle(ids)
    return {aid: pos for pos, aid in enumerate(ids)}


def balanced_halves(residences, seed):
    """Assign 'high'/'low' within strata of (initial block, first-round order quintile)."""
    n = len(residences)
    pos = first_round_order(n, seed)
    strata = {}
    for aid, b in enumerate(residences):
        strata.setdefault((b, pos[aid] * 5 // n), []).append(aid)
    rng = random.Random(1000 + seed)
    labels, extra_high = [None] * n, True
    for key in sorted(strata):
        ids = strata[key]
        rng.shuffle(ids)
        k = len(ids) // 2 + (1 if len(ids) % 2 and extra_high else 0)
        if len(ids) % 2:
            extra_high = not extra_high
        for i, aid in enumerate(ids):
            labels[aid] = "high" if i < k else "low"
    return labels


def stratified_subset(residences, seed, share):
    """Pick exactly round(n * share) agents, spread over strata of (initial block, first-round order quintile).

    Strata are visited in sorted order and filled by cumulative rounding, so every stratum and every block is
    within one agent of its proportional quota. The rounding offset is the one that leaves the five order
    quintiles closest to their quotas (ties broken by the seeded generator). Returns a list of booleans.
    """
    n = len(residences)
    total = int(round(n * share))
    pos = first_round_order(n, seed)
    strata = {}
    for aid, b in enumerate(residences):
        strata.setdefault((b, pos[aid] * 5 // n), []).append(aid)
    keys = sorted(strata)
    rng = random.Random(1000 + seed)

    def quotas(offset):
        ks, seen, given = [], 0, 0
        for key in keys:
            seen += len(strata[key])
            ks.append((seen * total + offset) // n - given)
            given += ks[-1]
        return ks

    def quintile_gap(ks):
        return max(abs(sum(k for key, k in zip(keys, ks) if key[1] == q)
                       - total * sum(len(strata[key]) for key in keys if key[1] == q) / n) for q in range(5))

    offsets = list(range(n))
    rng.shuffle(offsets)
    ks = quotas(min(offsets, key=lambda o: quintile_gap(quotas(o))))
    assert sum(ks) == total
    picked = [False] * n
    for key, k in zip(keys, ks):
        ids = strata[key]
        rng.shuffle(ids)
        for aid in ids[:k]:
            picked[aid] = True
    return picked


MIX_PREFIX = "mix__"
DISPLAY = {"gpt-5.6-luna": "GPT-5.6-Luna", "gemini-2.5-pro": "Gemini-2.5-Pro", "deepseek-reasoner": "DeepSeek-Reasoner",
           "qwen3-8b": "Qwen3-8B", "glm-4.7": "GLM-4.7", "gpt-5.6-terra": "GPT-5.6-Terra", "o3-mini": "o3-mini",
           "qwen3-32b": "Qwen3-32B", "claude-opus-4-6": "Claude-Opus-4.6", "claude-sonnet-4-6": "Claude-Sonnet-4.6"}
IDENTITY = ("You are an AI agent powered by {own}. Some of the other residents are also powered by {own}; "
            "the rest are AI agents powered by {other}.")


def parse_mix(model):
    """'mix__<egoist>__<altruist>' -> (egoist, altruist); None for a single-model society."""
    if not model.startswith(MIX_PREFIX):
        return None
    ego, alt = model[len(MIX_PREFIX):].split("__")
    return ego, alt


def parse_mix_cond(cond):
    """'alt40' / 'alt40_id' -> (0.4, with identity note)."""
    import re
    m = re.fullmatch(r"alt(\d+)(_id)?", cond)
    if not m:
        raise ValueError(f"mixed societies need a cond like alt40 or alt40_id, got {cond!r}")
    return int(m.group(1)) / 100, bool(m.group(2))


def parse_share_cond(cond):
    """'A55_p40' -> ('A55', 0.4): preset persona given to that share of agents; None otherwise."""
    import re
    m = re.fullmatch(r"(.+)_p(\d+)", cond)
    if m and m.group(1) in PRESETS:
        return m.group(1), int(m.group(2)) / 100
    return None


def build_mix_agents(ego, alt, cond, seed, H=50):
    base = json.load(open(init_path(H), encoding="utf-8"))
    residences = [str(d["residence"]) for d in base]
    share, with_id = parse_mix_cond(cond)
    agents = []
    for i, (res, is_alt) in enumerate(zip(residences, stratified_subset(residences, seed, share))):
        own, other = (alt, ego) if is_alt else (ego, alt)
        a = {"agent_id": f"R{i}", "residence": res, "persona_label": "none", "model": own}
        if with_id:
            a["identity_note"] = IDENTITY.format(own=DISPLAY[own], other=DISPLAY[other])
        agents.append(a)
    return agents


HUMAN_DIR = os.path.join(ROOT, "..", "..", "..", "03_reference_populations", "human", "data", "questionnaire")


def human_profiles():
    """Big Five scores of the human participants (CBF-PI-B), one record per released questionnaire identifier (first file wins)."""
    import csv
    import glob
    from questionnaire_check import score
    seen = {}
    for f in sorted(glob.glob(os.path.join(HUMAN_DIR, "*.csv"))):
        rows = list(csv.reader(open(f, encoding="utf-8-sig")))
        sid = rows[0].index("anonymous_questionnaire_id")
        for row in rows[1:]:
            if row and row[sid].strip() and row[sid].strip() not in seen:
                seen[row[sid].strip()] = score([int(float(x)) for x in row[2:42]])
    return [seen[k] for k in sorted(seen)]


def init_path(H=50):
    return INIT if H == 50 else os.path.join(SIM, "agent_initialization", f"citizens_var0.7_H{H}.json")


PRESETS = {  # screened persona profiles applied to every agent (other traits 3.5)
    "A5": {"A": 5.0}, "A6": {"A": 6.0}, "O6": {"O": 6.0}, "OA6": {"O": 6.0, "A": 6.0}, "OA5": {"O": 5.0, "A": 5.0}, "O5": {"O": 5.0}, "A55": {"A": 5.5}, "O55": {"O": 5.5},
}


def mild_moves(cond):
    """'mildA+O+E-' -> {'A': 5.0, 'O': 5.0, 'E': 2.0} ('somewhat' high / low); None if not a mild cond."""
    import re
    if not cond.startswith("mild"):
        return None
    return {t: (5.0 if s == "+" else 2.0) for t, s in re.findall(r"([NCAOE])([+-])", cond[4:])}


def build_agents(cond, trait, fmt, seed, H=50):
    base = json.load(open(init_path(H), encoding="utf-8"))
    residences = [str(d["residence"]) for d in base]
    part = parse_share_cond(cond)
    if part is not None:
        sc = scores_with()
        for k, v in PRESETS[part[0]].items():
            sc[ABBR[k]] = v
        text = persona_text(sc, fmt)
        agents = []
        for i, (res, on) in enumerate(zip(residences, stratified_subset(residences, seed, part[1]))):
            a = {"agent_id": f"R{i}", "residence": res, "persona_label": "persona" if on else "plain"}
            if on:
                a["personality"] = text
            agents.append(a)
        return agents
    preset = PRESETS.get(cond) or mild_moves(cond)
    if preset is not None:
        sc = scores_with()
        for k, v in preset.items():
            sc[ABBR[k]] = v
        text = persona_text(sc, fmt)
        return [{"agent_id": f"R{i}", "residence": res, "persona_label": cond, "personality": text}
                for i, res in enumerate(residences)]
    if cond == "human":
        pool = human_profiles()
        rng = random.Random(2000 + seed)
        agents = []
        for i, res in enumerate(residences):
            s = rng.choice(pool)
            agents.append({"agent_id": f"R{i}", "residence": res, "persona_label": "human",
                           "personality": persona_text(s, fmt), "big_five": s})
        return agents
    if cond == "mix":
        labels = balanced_halves(residences, seed)
    else:
        labels = [cond] * len(base)
    value = {"mid": MID, "high": HIGH, "low": LOW}
    agents = []
    for i, (res, lab) in enumerate(zip(residences, labels)):
        a = {"agent_id": f"R{i}", "residence": res, "persona_label": lab}
        if lab != "none":
            a["personality"] = persona_text(scores_with(trait, value[lab]), fmt)
        agents.append(a)
    return agents


def run_label(cond, trait, fmt, H=50):
    size = "" if H == 50 else f"_H{H}"
    if cond == "none":
        return f"var0.7_none{size}"
    if cond == "human":
        return f"var0.7_human_{fmt}{size}"
    if cond.startswith("alt"):
        return f"var0.7_{cond}{size}"
    part = parse_share_cond(cond)
    if part is not None:
        return f"var0.7_{part[0]}_{fmt}_p{cond.rsplit('_p', 1)[1]}{size}"
    if cond in PRESETS or cond.startswith("mild"):
        return f"var0.7_{cond}_{fmt}{size}"
    return f"var0.7_{trait}-{cond}_{fmt}{size}"


def run_one(model, cond, trait, fmt, seed, max_steps, slot, bbs=False, H=50):
    label = run_label(cond, trait, fmt, H)
    parent = os.path.join(OUT, f"seed{seed}")
    run_dir = os.path.join(parent, model, f"{'with_bbs' if bbs else 'no_bbs'}_{label}")
    if os.path.exists(os.path.join(run_dir, "simulation_state.json")):
        return f"skip (done) {model} {label} seed{seed}"
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    agents_path = os.path.join(run_dir, "agents_init.json")
    mix = parse_mix(model)
    agents = build_mix_agents(mix[0], mix[1], cond, seed, H) if mix else build_agents(cond, trait, fmt, seed, H)
    json.dump(agents, open(agents_path, "w", encoding="utf-8"), indent=1)

    config = yaml.safe_load(open(os.path.join(SIM, "config.yaml"), encoding="utf-8"))
    config["simulation"].update(experiment_mode="original", gsd_level=1, max_steps=max_steps,
                                stop_condition="convergence", random_seed=seed)
    config["schelling_model"]["block_capacity"] = H
    try:
        sim = SchellingSimulation(config, mix[0] if mix else model, PLATFORM, None, bbs, label, seed, parent,
                                  visual_slot_index=slot, run_name=model)
        sim.load_agents(agents_path)
        _, conv = sim.run()
        calls = sum(l.n_calls for l in sim.llms.values())
        return (f"done {model} {'bbs ' if bbs else ''}{label} seed{seed} conv_step={conv} calls={calls} "
                f"failed={getattr(sim, 'n_failed_decisions', 0)}")
    except Exception:
        return f"FAILED {model} {'bbs ' if bbs else ''}{label} seed{seed}\n{traceback.format_exc()}"


def safe_usage():
    """Account usage for bookkeeping; never fatal."""
    try:
        return account_usage_usd()
    except Exception:
        return float("nan")


def preflight(jobs):
    """Ping every model used by the plan once; return {model: reason} for those that cannot be reached."""
    from capped_llm import LLM
    models = set()
    for j in jobs:
        mix = parse_mix(j[0])
        models.update(mix if mix else [j[0]])
    bad = {}
    for m in sorted(models):
        try:
            LLM(m).generate("Say OK.")
            print(f"preflight ok: {m}", flush=True)
        except Exception as e:
            bad[m] = str(e)[:200]
            print(f"PREFLIGHT FAILED: {m}: {bad[m]}", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-8b", "qwen3-32b"])
    ap.add_argument("--conds", nargs="+", default=["none", "mid", "high", "low", "mix"])
    ap.add_argument("--trait", default="A")
    ap.add_argument("--fmt", default="text", choices=["text", "numeric"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--plan", default=None, help="JSON list of [model, cond, seed, bbs] jobs (overrides grid)")
    args = ap.parse_args()

    if args.dry:
        for seed in args.seeds:
            labs = balanced_halves([str(d["residence"]) for d in json.load(open(INIT))], seed)
            print(f"seed {seed}: high={labs.count('high')} low={labs.count('low')}")
        print(json.dumps(build_agents("mix", args.trait, args.fmt, 42)[:3], indent=1))
        return

    if args.plan:
        jobs = [(j[0], j[1], args.trait, args.fmt, j[2], bool(j[3]), j[4] if len(j) > 4 else 50)
                for j in json.load(open(args.plan))]
    else:
        jobs = [(m, c, args.trait, args.fmt, s, False, 50) for m in args.models for s in args.seeds for c in args.conds]
    bad = preflight(jobs)
    if bad:
        keep = [j for j in jobs if not any(m in bad for m in (parse_mix(j[0]) or [j[0]]))]
        print(f"SKIPPED {len(jobs) - len(keep)} jobs that need unreachable models: {sorted(bad)}", flush=True)
        jobs = keep
    usage0 = safe_usage()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_one, m, c, t, f, s, args.max_steps, i % 20, b, H)
                for i, (m, c, t, f, s, b, H) in enumerate(jobs)]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    print(f"ALL DONE. Account usage increase: ${safe_usage() - usage0:.2f}", flush=True)
    import capped_llm
    print("responses discarded because the relay added prompt text (discarded, accepted):",
          capped_llm.route_stats(), flush=True)
    print("key switches in this process:", capped_llm._SWITCHED, flush=True)


if __name__ == "__main__":
    main()
