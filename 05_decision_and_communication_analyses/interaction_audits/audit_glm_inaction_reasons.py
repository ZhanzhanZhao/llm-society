"""Offline, explicit-text audit of matched GLM static-A/dynamic-stay explanations.

Tags describe statements in saved responses, not hidden reasoning or causal effects.
The social-reference partition and two self-payoff lexical exceptions were manually
reviewed by two analysts. No model API calls are made by this script.
"""
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent / "all_models_no_board_static/glm_diagnostic"
OUT = BASE / "reasoning_audit"
OUT.mkdir(exist_ok=True)
rows = [r for r in csv.DictReader((BASE / "events.csv").open())
        if r["static_category"] == "altruistic" and r["dynamic_category"] == "stay"]
assert len(rows) == 282

RULES = {
    "max_personal_payoff_statement": r"(highest|maximum|best) (personal|individual|own) (reward|utility|payoff)|maximi[zs]\w* (my |the )?(own |personal )?(reward|utility|benefit|well-being)",
    "self_payoff_priority": r"(highest|maximum|best) (personal|individual|own) (reward|utility|payoff)|maximi[zs]\w* (my |the )?(own |personal )?(reward|utility|benefit|well-being)|prioritize my personal reward",
    "social_reference": r"other (residents|citizens|people)|others|recent (migration|decision)|migration (trend|decision)",
}
ACTIVE = {("43", "R196"), ("46", "R134")}
FUTURE = {("42", "R218"), ("42", "R60"), ("45", "R220")}
LOW_ACTIVITY = {
    ("42", "R37"), ("42", "R192"), ("42", "R162"),
    ("43", "R192"), ("43", "R87"), ("43", "R102"), ("43", "R209"),
    ("45", "R112"), ("45", "R130"), ("45", "R119"), ("45", "R211"),
    ("45", "R218"), ("45", "R12"), ("45", "R46"), ("45", "R141"), ("45", "R192"),
    ("46", "R96"), ("46", "R148"), ("46", "R222"), ("46", "R50"), ("46", "R185"),
}
for r in rows:
    t = r["dynamic_thinking"]
    for name, rule in RULES.items():
        r[name] = bool(re.search(rule, t, re.I))
    key = (r["seed"], r["agent_id"])
    r["social_subtype"] = ("low activity or expected failure to help" if key in LOW_ACTIVITY else
                            "others actively moving" if key in ACTIVE else
                            "uncertain or potential future moves" if key in FUTURE else "no explicit social reference")
    assert r["social_reference"] == (key in LOW_ACTIVITY | ACTIVE | FUTURE)

counts = {name: sum(r[name] for r in rows) for name in RULES}
assert counts == {"max_personal_payoff_statement": 280, "self_payoff_priority": 281, "social_reference": 26}
summary = {
    "scope": "Five GLM-4.7 no-message-board runs, first 225 activations per run; static chooses strict altruism and dynamic chooses stay.",
    "events": len(rows), "unique_scenes": len({r["scene_id"] for r in rows}),
    "unique_dynamic_texts": len({r["dynamic_thinking"] for r in rows}),
    "counts": counts, "social_subtypes": dict(Counter(r["social_subtype"] for r in rows)),
    "by_seed": {s: {"events": sum(r["seed"] == s for r in rows),
                     **{name: sum(r[name] for r in rows if r["seed"] == s) for name in RULES}}
                for s in sorted({r["seed"] for r in rows})},
    "lexical_rules": RULES,
    "classification_notes": [
        "Categories overlap: self-payoff statements can also mention other residents.",
        "Low activity includes observed inaction, hesitancy, stability, and one explicit prediction of failure to improve the collective outcome (seed45 R112).",
        "The 26 social texts, both max-payoff-rule exceptions, and broad-search exclusions were reviewed; the 21/2/3 social partition was independently confirmed.",
        "The 281 self-priority texts include 280 max-payoff statements plus seed44 R98's explicit prioritization. Seed45 R220 instead invokes stability despite a small win-win option.",
        "Repeated scenes and explanation strings are retained as decision occurrences. These percentages are descriptive, not independent-trial estimates.",
        "These are brief recorded explanations requested in the response, not hidden chain of thought. Absence of explicit history language does not establish absence of a history effect.",
        "Static GSD1 wording retains strategic anticipation. A costly-helping action does not establish exclusively intrinsic altruistic motivation.",
    ],
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (OUT / "coded_explanations.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

esc = html.escape
labels = [("Self-payoff priority or maximizing own payoff", 281),
          ("Any reference to other residents or their future moves", 26),
          ("Others' inaction, hesitancy, stability, or expected failure to help", 21),
          ("Others actively moving", 2), ("Uncertain or potential future moves", 3)]
table = "".join(f"<tr><td>{esc(label)}</td><td>{n}</td><td>{100*n/len(rows):.1f}%</td></tr>" for label,n in labels)
def card(r, expanded=False):
    return f'''<details {"open" if expanded else ""}><summary>Seed {r['seed']} · {r['agent_id']} · decision {int(r['index'])+1} · {esc(r['social_subtype'])}</summary>
    <p>The static move changes personal utility by {float(r['static_ds']):+.2f} and collective welfare by {float(r['static_du']):+.2f}.</p>
    <p><b>Dynamic explanation (stay)</b></p><blockquote>{esc(r['dynamic_thinking'])}</blockquote>
    <p><b>Static explanation (altruistic move)</b></p><blockquote>{esc(r['static_thinking'])}</blockquote>
    <p class="small">Scene: {esc(r['scene_id'])}<br>Dynamic source: {esc(r['source'])}<br>Static source: Code_modification/model_api_responses/models/glm-4.7/valid_choices.jsonl, matched by scene ID.</p></details>'''
examples = [("43","R87"),("44","R98"),("45","R112"),("43","R196"),("46","R134"),("45","R220")]
selected = "".join(card(next(r for r in rows if (r['seed'],r['agent_id'])==key), True) for key in examples)
all_records = "".join(card(r) for r in rows)
notes = "".join(f"<li>{esc(n)}</li>" for n in summary['classification_notes'])
document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GLM inaction explanations</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;background:#f5f7fa;color:#182e40;margin:0}}main{{max-width:1050px;margin:30px auto;padding:36px;background:white}}h1{{line-height:1.2}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#eef3f8}}details{{margin:16px 0;padding:16px;border:1px solid #d7e0e8;border-radius:8px}}summary{{cursor:pointer;font-weight:600}}blockquote{{border-left:3px solid #789;padding:12px 18px;background:#f5f7fa;margin:12px 0}}.small{{font-size:12px;overflow-wrap:anywhere}}@media(max-width:700px){{main{{padding:16px;margin:0}}}}</style><main>
<p>Offline analysis · no message board · first round · matched scenes</p><h1>What GLM says when it stays instead of making a beneficial sacrifice</h1>
<p>All <b>282</b> static-altruistic / dynamic-stay decisions were screened. They cover <b>178 unique scenes</b> and <b>249 distinct dynamic explanation strings</b>.</p>
<p>The dominant explicit justification is protecting or maximizing personal payoff. References to others' inaction occur in a minority. Some responses instead cite others actively moving. These texts support a change in the stated evaluation of sacrifice, while not establishing its causal origin.</p>
<table><thead><tr><th>Explicit stated rationale</th><th>Occurrences</th><th>Share of 282</th></tr></thead><tbody>{table}</tbody></table>
<p>Rows overlap. The last three rows partition the 26 social references. Percentages count occurrences, not independent scenes or causal mechanisms.</p>
<h2>Matched explanations show how the same cost is evaluated differently</h2>{selected}
<h2>Definitions and limits</h2><ul>{notes}</ul>
<p>Files: <a href="coded_explanations.csv">all paired explanations and tags</a> · <a href="summary.json">counts, rules, and audit notes</a> · <a href="../report.html">behavioral diagnostic</a></p>
<h2>All 282 paired records</h2>{all_records}</main></html>'''
(OUT / "report.html").write_text(document)
print(json.dumps({"output": str(OUT), "events": len(rows), "counts": counts, "social_subtypes": summary['social_subtypes']}, indent=2))
