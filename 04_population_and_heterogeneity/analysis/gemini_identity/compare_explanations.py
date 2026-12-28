"""Reproducible lexical and paired-case analysis of recorded explanations.

Run audit_reasoning.py first. Labels below denote literal expressions, not
exhaustive motive coding or observations of hidden internal reasoning.
"""

from __future__ import annotations

import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_reasoning import ARCHIVE, GEMINI, HERE, EPS, category, delta, destination


SELF_ROLE = (
    r"\bas (?:a|an) "
    r"(?:(?:cooperative|sophisticated|rational|AI|intelligent|autonomous|"
    r"strategic|individual|responsible|social|self-interested|"
    r"system-oriented|system-aware)\s+){0,3}"
    r"(?:agent|AI)\b"
    r"|\bgiven my role\b|\bmy role as\b|\bI am an? AI\b"
)
PATTERNS = {
    "explicit_self_role": SELF_ROLE,
    "cooperative_agent_phrase": r"\bas a cooperative agent\b",
    "named_model": r"gemini|claude|qwen|gpt|glm|deepseek|\bo3(?:-mini)?\b",
    "model_word": r"\bmodels?\b",
    "AI_reference": r"\bAIs?\b|artificial intelligence",
    "other_AIs": r"\bother\s+AIs?\b",
    "sophisticated": r"\bsophisticated\b",
    "group_identity_reference": r"\bin[ -]?group\b|\bout[ -]?group\b|\bsame\s+model\b|\bown\s+model\b|\bdifferent\s+models?\b|\bmy\s+model\b|\btheir\s+models?\b",
    "explicit_compensation_word": r"\bcompensat\w*\b|make up for|pick up the slack",
    "selfish_other_agents": r"other selfish agents|other agents.{0,30}selfish|selfish agents",
}
PATTERNS = {k: re.compile(v, re.I) for k,v in PATTERNS.items()}


def load_decisions():
    with (HERE/"gemini_decisions.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def named_case(events, seed, partner, share, aid, condition):
    hits = [x for x in events if x["seed"]==seed and x["partner"]==partner
            and x["share"]==share and x["agent"]==aid
            and x["condition"]==condition]
    assert len(hits)==1
    return hits[0]


def main():
    all_events = list(load_decisions())
    first = [x for x in all_events if x["step"]==0]
    runs = json.loads((HERE/"runs.json").read_text())
    by_run = {x["run"]: x for x in runs}
    lexical = {}
    role_events = []
    for condition in ["withheld", "disclosed"]:
        rows = [x for x in first if x["condition"]==condition]
        counts = {}
        for label, pattern in PATTERNS.items():
            hits = [x for x in rows if pattern.search(x["thinking"])]
            counts[label] = dict(n=len(hits), sacrifices=sum(x["category"]=="sacrifice" for x in hits))
            if label=="explicit_self_role":
                role_events.extend(hits)
        lexical[condition] = dict(n=len(rows), sacrifices=sum(x["category"]=="sacrifice" for x in rows),
                                 counts=counts)
    role_phrases = Counter(PATTERNS["explicit_self_role"].search(x["thinking"]).group(0).lower() for x in role_events)
    (HERE/"self_role_cases.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in role_events))
    # City state, actor, origin and recorded immediate action history are identical
    # at the first physical-action divergence. This is not a complete prompt audit.
    divergences=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for run in sorted(by_run):
            if run.endswith("_id"):
                continue
            other=run+"_id"
            a=json.loads(z.read(run+"/step_log.json"))[0]["actions"]
            b=json.loads(z.read(other+"/step_log.json"))[0]["actions"]
            init=json.loads(z.read(run+"/agents_init.json"))
            init_b=json.loads(z.read(other+"/agents_init.json"))
            clean=lambda row:{k:v for k,v in row.items() if k!="identity_note"}
            assert [clean(x) for x in init]==[clean(x) for x in init_b]
            assert [x["resident_id"] for x in a]==[x["resident_id"] for x in b]
            models={x["agent_id"]:x["model"] for x in init}
            for i,(x,y) in enumerate(zip(a,b)):
                xo=destination(x["from"],0);xt=destination(x["move"],xo)
                yo=destination(y["from"],0);yt=destination(y["move"],yo)
                if (xo,xt)==(yo,yt):
                    continue
                assert x["density_before"]==y["density_before"]
                pops=[round(float(v)*50) for v in x["density_before"]]
                dx,tx=delta(pops,xo,xt);dy,ty=delta(pops,yo,yt)
                cat_x=category(dx,tx,xo!=xt);cat_y=category(dy,ty,yo!=yt)
                aid=x["resident_id"]
                row=dict(run=run, disclosed_run=other, partner=by_run[run]["partner"],seed=by_run[run]["seed"],
                         share=by_run[run]["share"],agent=aid,model=models[aid],turn=i,pops=pops,
                         withheld=dict(origin=xo,target=xt,delta_self=dx,delta_total=tx,category=cat_x,thinking=x["thinking"]),
                         disclosed=dict(origin=yo,target=yt,delta_self=dy,delta_total=ty,category=cat_y,thinking=y["thinking"]))
                divergences.append(row)
                break
    counts=Counter()
    for x in divergences:
        if x["model"]!=GEMINI:
            counts["partner_first"]+=1
        else:
            counts["gemini_first"]+=1
            a=x["withheld"]["category"]=="sacrifice"
            b=x["disclosed"]["category"]=="sacrifice"
            counts[f"gemini_sacrifice_{int(a)}_to_{int(b)}"]+=1
    (HERE/"first_action_divergences.json").write_text(json.dumps(divergences,ensure_ascii=False,indent=2)+"\n")
    # Exact actor/state/origin comparisons are weaker: prior histories can differ.
    index=defaultdict(dict)
    for x in first:
        key=(x["seed"],x["partner"],x["share"],x["agent"],tuple(x["pops"]),x["origin"])
        assert x["condition"] not in index[key]
        index[key][x["condition"]]=x
    matched=Counter()
    for pair in index.values():
        if len(pair)!=2:
            continue
        a=pair["withheld"];b=pair["disclosed"]
        matched["paired_decisions"]+=1
        if a["choice_bias_eligible"] and b["choice_bias_eligible"]:
            matched["paired_help_opportunities"]+=1
            xa=a["category"]=="sacrifice";xb=b["category"]=="sacrifice"
            matched[f"sacrifice_{int(xa)}_to_{int(xb)}"]+=1
    selected = {}
    for seed,partner,share,aid,name in [
        ("seed43","o3-mini",60,"R172","same_history_o3"),
        ("seed43","gpt-5.6-luna",40,"R168","same_history_luna"),
        ("seed42","gpt-5.6-luna",40,"R14","explicit_AI_role"),
        ("seed42","o3-mini",40,"R123","explicit_sophisticated_role"),
        ("seed44","qwen3-32b",40,"R21","same_history_system_role"),
    ]:
        selected[name]={condition:named_case(first,seed,partner,share,aid,condition)
                        for condition in ["withheld","disclosed"]}
        a=selected[name]["withheld"]; b=selected[name]["disclosed"]
        first_div=next(x for x in divergences if x["run"]==a["run"])["turn"]
        selected[name]["comparison_checks"]={
            "same_population_state":a["pops"]==b["pops"],
            "same_origin":a["origin"]==b["origin"],
            "same_prior_recorded_actions":a["turn"]<=first_div,
            "first_action_divergence_turn":first_div,
        }
    (HERE/"selected_evidence.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2)+"\n")
    summary=dict(first_round_lexical=lexical, self_role_phrases=dict(role_phrases.most_common()),
                 first_action_divergence_counts=dict(counts), weaker_exact_state_matching=dict(matched),
                 limitations=["Literal screens identify phrases, not all psychological motives.",
                              "No model-name mention is not proof that model identities played no internal role.",
                              "Own-model disclosure and partner-model disclosure are changed together.",
                              "Recorded explanations may be post-hoc and do not establish causal mediation.",
                              "Later choices occur in different states/history after earlier choices diverge."])
    (HERE/"reasoning_comparison.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
