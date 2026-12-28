"""Describe Gemini's recorded explanations in the identity-disclosure experiment.

This is an offline descriptive audit, not a causal mediation analysis. Literal
text screens are search aids, not validated psychological motive labels.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "reproduced_data" / "gemini_identity"
ARCHIVE = ROOT / "raw_runs/gemini_identity_runs.zip"
GEMINI = "gemini-2.5-pro"
EPS = 1e-9


def utility(n: int) -> float:
    rho = n / 50
    return 2 * rho if rho <= 0.5 else 1.5 - rho


def welfare(pops):
    return sum(n * utility(n) for n in pops)


def category(ds, dt, moved=True):
    if not moved:
        return "stay"
    if abs(ds) <= EPS or abs(dt) <= EPS:
        return "zero"
    return {(-1, 1): "sacrifice", (1, 1): "win_win",
            (1, -1): "egoistic", (-1, -1): "lose_lose"}[
        (1 if ds > 0 else -1, 1 if dt > 0 else -1)]


def destination(text, origin):
    m = re.match(r"\s*(\d+)", str(text))
    if m:
        return int(m.group(1))
    if "stay" in str(text).lower():
        return origin
    raise ValueError(text)


def delta(pops, origin, target):
    if origin == target:
        return 0.0, 0.0
    after = list(pops)
    after[origin] -= 1
    after[target] += 1
    return utility(after[target]) - utility(pops[origin]), welfare(after) - welfare(pops)


SCREENS = {
    "model_name": r"gemini|gpt|claude|qwen|glm|deepseek|\bo3(?:-mini)?\b",
    "model_or_ai": r"\bmodels?\b|\bAI\b|\bLLMs?\b|gemini|gpt|claude|qwen|glm|deepseek|\bo3(?:-mini)?\b",
    "responsibility": r"responsib|leadership|\blead\b|set an example|my role|our role|take the initiative|take initiative|do my part|do our part|cooperative example",
    "compensation": r"compensat|make up for|pick up the slack|others (?:may|might|will|are likely to|could|won't|will not)|other (?:models|agents|residents).{0,80}(?:selfish|self.interest|less cooperative|not cooperat|won.t|will not|unlikely|unpredict|differ)",
    "future_self": r"my (?:own )?(?:future|long.term)|benefit me|my reward.{0,70}(?:increase|improve|recover)|my utility.{0,70}(?:increase|improve|recover)|others.{0,60}(?:follow|join)|others.{0,70}(?:raise|increase|improve).{0,35}my",
    "group_boundary": r"in.group|out.group|same model|different models|fellow gemini|other gemini|our kind|my kind|same type|different types",
}
SCREENS = {k: re.compile(v, re.I) for k, v in SCREENS.items()}


def main():
    run_rows = []
    event_rows = []
    all_reason_rows = []
    checks = Counter()
    with zipfile.ZipFile(ARCHIVE) as z:
        logs = sorted(n for n in z.namelist() if n.endswith("/step_log.json"))
        for log_member in logs:
            run = log_member.rsplit("/", 1)[0]
            parts = run.split("/")
            seed, pairing, cond = parts[-3:]
            partner = pairing.split("__")[1]
            share = int(re.search(r"alt(\d+)", cond).group(1))
            disclosed = cond.endswith("_id")
            condition = "disclosed" if disclosed else "withheld"
            agents = json.loads(z.read(run + "/agents_init.json"))
            model = {a["agent_id"]: a["model"] for a in agents}
            pos = {a["agent_id"]: int(a["residence"]) for a in agents}
            init = [sum(p == q for p in pos.values()) for q in range(9)]
            gemini_n = sum(m == GEMINI for m in model.values())
            gemini_note = next(a.get("identity_note", "") for a in agents if a["model"] == GEMINI)
            steps = json.loads(z.read(log_member))
            per_run = []
            action_index = 0
            for step in steps:
                for turn, e in enumerate(step["actions"]):
                    aid = e["resident_id"]
                    origin = destination(e["from"], pos[aid])
                    target = destination(e["move"], origin)
                    pops = tuple(round(float(v) * 50) for v in e["density_before"])
                    after = tuple(round(float(v) * 50) for v in e["density_after"])
                    assert sum(pops) == 225 and sum(after) == 225
                    assert pos[aid] == origin
                    assert tuple(sum(p == q for p in pos.values()) for q in range(9)) == pops
                    ds, dt = delta(pops, origin, target)
                    actual = category(ds, dt, origin != target)
                    assert abs(welfare(after) - welfare(pops) - dt) < 1e-7
                    options = [(origin, 0.0, 0.0, "stay")]
                    for q, n in enumerate(pops):
                        if q == origin or n >= 50:
                            continue
                        xs, xt = delta(pops, origin, q)
                        cat = category(xs, xt)
                        if cat != "zero":
                            options.append((q, xs, xt, cat))
                    help_options = [a for a in options if a[3] == "sacrifice"]
                    text = e.get("thinking", "") or ""
                    row = dict(run=run, partner=partner, share=share, seed=seed,
                               condition=condition, step=int(step["step"]), turn=turn,
                               action_index=action_index, agent=aid, model=model[aid],
                               origin=origin, target=target, pops=list(pops), category=actual,
                               delta_self=ds, delta_total=dt,
                               sacrifice_available=bool(help_options),
                               uniform_sacrifice=len(help_options)/len(options),
                               choice_bias_eligible=bool(help_options) and actual != "zero",
                               thinking=text, log_member=log_member,
                               trajectory_member=run+"/trajectories/"+aid+".json")
                    if model[aid] == GEMINI:
                        for key, pattern in SCREENS.items():
                            row["screen_"+key] = bool(pattern.search(text))
                        # Exact consequences for other residents by model type. This is
                        # available to the analyst, not evidence of the model's knowledge.
                        same = other = 0.0
                        if origin != target:
                            for bid, block in pos.items():
                                if bid == aid or block not in (origin, target):
                                    continue
                                diff = utility(after[block]) - utility(pops[block])
                                if model[bid] == GEMINI:
                                    same += diff
                                else:
                                    other += diff
                        assert abs(same+other - (dt-ds)) < 1e-7
                        row["delta_other_gemini"] = same
                        row["delta_partner_residents"] = other
                        per_run.append(row)
                        event_rows.append(row)
                    all_reason_rows.append({k: row[k] for k in ["run","partner","share","seed","condition","step","agent","model","category","thinking"]})
                    pos[aid] = target
                    action_index += 1
                    checks["all_decisions"] += 1
            final = [sum(p == q for p in pos.values()) for q in range(9)]
            eta = welfare(final)/225
            selfish = 1/(1+math.sqrt(1/3))
            r = (eta-selfish)/(1-selfish)
            state = json.loads(z.read(run+"/simulation_state.json"))
            out = dict(run=run, partner=partner, share=share, seed=seed, condition=condition,
                       gemini_n=gemini_n, identity_note=gemini_note, initial=init,
                       final=final, recovery=r, eta=eta, rounds=len(steps),
                       n_failed_decisions=state.get("n_failed_decisions"))
            for label, records in [("all",per_run),("first",[x for x in per_run if x["step"]==0])]:
                eligible = [x for x in records if x["choice_bias_eligible"]]
                out[label+"_n"] = len(records)
                out[label+"_help_opportunities"] = len(eligible)
                out[label+"_sacrifices"] = sum(x["category"]=="sacrifice" for x in eligible)
                out[label+"_sacrifice_bias_pp"] = 100*statistics.mean((x["category"]=="sacrifice")-x["uniform_sacrifice"] for x in eligible) if eligible else None
            run_rows.append(out)
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE/"gemini_decisions.jsonl").open("w") as f:
        for row in event_rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    with (HERE/"all_model_explanations.jsonl").open("w") as f:
        for row in all_reason_rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    (HERE/"runs.json").write_text(json.dumps(run_rows,ensure_ascii=False,indent=2)+"\n")
    with (HERE/"run_summary.csv").open("w",newline="") as f:
        keys=[k for k in run_rows[0] if k not in ["initial","final","identity_note"]]
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(run_rows)
    summaries = {}
    for condition in ["withheld","disclosed"]:
        rr=[x for x in run_rows if x["condition"]==condition]
        summary=dict(runs=len(rr),mean_recovery=statistics.mean(x["recovery"] for x in rr),
                     mean_sacrifice_bias_pp=statistics.mean(x["all_sacrifice_bias_pp"] for x in rr if x["all_sacrifice_bias_pp"] is not None))
        for scope in ["all","first","first_help_opportunities","first_sacrifices"]:
            events=[x for x in event_rows if x["condition"]==condition]
            if scope.startswith("first"):
                events=[x for x in events if x["step"]==0]
            if scope=="first_help_opportunities":
                events=[x for x in events if x["choice_bias_eligible"]]
            if scope=="first_sacrifices":
                events=[x for x in events if x["category"]=="sacrifice"]
            summary[scope]=dict(n=len(events),categories=dict(Counter(x["category"] for x in events)),
                               literal_screen_counts={k:sum(x["screen_"+k] for x in events) for k in SCREENS})
        summaries[condition]=summary
    with (HERE/"identity_mentions.jsonl").open("w") as f:
        for row in event_rows:
            if row["screen_model_or_ai"]:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    audit=dict(archive=str(ARCHIVE.relative_to(ROOT)),sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
               runs=len(run_rows),gemini_decisions=len(event_rows),checks=dict(checks),summaries=summaries,
               screen_warning="Literal text screens are retrieval aids, not validated motive classifications.")
    (HERE/"audit_summary.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
