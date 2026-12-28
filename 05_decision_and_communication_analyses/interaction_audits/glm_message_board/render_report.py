"""Render the offline GLM board audit; inspect logged snapshots and one local sequence."""
import html
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
outcomes = json.loads((HERE / "outcomes_audit.json").read_text())
messages = json.loads((HERE / "messages_audit.json").read_text())
esc = html.escape

def source_record(record):
    path = Path(record["source"])
    if not path.is_absolute():
        path = ROOT / path
    return next(r for r in json.loads(path.read_text())["migration_history"] if r["step"] == 0)

snapshot_audit = []
for run in outcomes["runs"]:
    if run["condition"] == "Present":
        snapshot = source_record(run["first_activation"])["context"]["message_board_snapshot"]
        assert snapshot == []
        snapshot_audit.append({"seed": run["seed"], "first_activation_board_snapshot": snapshot})
pair = next(p for p in outcomes["paired_checks"] if p["seed"] == 43)
pair_snapshot = source_record(pair["first_divergence_board"])["context"]["message_board_snapshot"]
assert len(pair_snapshot) == 1 and pair_snapshot[0]["count"] == 4

run42 = next(r for r in outcomes["runs"] if r["condition"] == "Present" and r["seed"] == 42)
directory = ROOT / run42["source"] / "trajectories"
records = {p.stem: next(r for r in json.loads(p.read_text())["migration_history"] if r["step"] == 0)
           for p in directory.glob("R*.json")}
order = sorted(records, key=lambda a: int(a[1:]))
random.Random(42).shuffle(order)
def utility(n):
    return n / 25 if n <= 25 else 1.5 - n / 50
def welfare(pop):
    return sum(n * utility(n) for n in pop.values())
sequence = []
for i in range(25, 32):
    actor = order[i]
    r = records[actor]
    if r["to_block"] != "5":
        continue
    pop = {k: v["population"] for k,v in r["context"]["options_considered"].items()}
    after = pop.copy()
    after[r["from_block"]] -= 1
    after[r["to_block"]] += 1
    sequence.append({"decision": i+1, "actor": actor, "destination_population_before": pop["5"],
                     "destination_population_after": after["5"],
                     "delta_self": utility(after["5"]) - utility(pop[r["from_block"]]),
                     "delta_welfare": welfare(after) - welfare(pop), "thinking": r["thinking"],
                     "source": str(directory / f"{actor}.json")})
assert [r["destination_population_after"] for r in sequence] == [20,21,22,23,24,25]
(HERE / "snapshot_and_sequence_audit.json").write_text(json.dumps({
    "first_snapshots": snapshot_audit, "seed43_R196_board_snapshot": pair_snapshot,
    "seed42_block5_sequence": sequence,
    "scope": "Observed local sequence, not a counterfactual rollout or estimated causal cascade."
}, indent=2) + "\n")

def fmt_stats(stats, percent=False):
    scale = 100 if percent else 1
    return f"{scale*stats['mean']:.2f}{'%' if percent else ''} ± {scale*stats['sample_sd']:.2f}"

summary_rows = []
for label, key, percent in [
    ("Normalized welfare in main table", "table_normalized_welfare", False),
    ("Fitted α in main table", "alpha", False),
    ("First-round altruistic uptake when an altruistic option exists", "first_round_altruism_rate_equal_seed", True),
]:
    summary_rows.append("<tr><td>"+label+"</td>"+"".join("<td>"+fmt_stats(outcomes['summary'][c][key],percent)+"</td>" for c in ["Absent","Present"])+"</tr>")
perseed = []
for seed in range(42,47):
    rs = [next(r for r in outcomes['runs'] if r['seed']==seed and r['condition']==c) for c in ['Absent','Present']]
    perseed.append(f"<tr><td>{seed}</td>"+"".join(f"<td>{r['table_macro']['poa']:.5f}</td><td>{r['first_round']['altruistic_selected']}/{r['first_round']['altruistic_opportunities']}</td>" for r in rs)+"</tr>")
posts = "".join(f"<tr><td>{p['seed']}</td><td>{p['first_round_order_1based']}</td><td>{esc(p['thinking'].split('[POST]',1)[1].strip())}</td></tr>" for p in messages['posts'])
quotes = "".join(f"<h3>{label}</h3><blockquote>{esc(pair[key]['thinking'])}</blockquote>" for label,key in [('No board','first_divergence_no_board'),('Board present','first_divergence_board')])
examples = []
for seed, actor in [(42,'R98'),(42,'R52'),(43,'R198'),(43,'R200'),(46,'R145')]:
    record = next(x for x in messages['selected_examples'] if x['seed']==seed and x['actor']==actor)
    examples.append(f"<details open><summary>Seed {seed}, {actor}, decision {record['first_round_order_1based']}: {esc(record['category'])}</summary><p>Δself={record['delta_self']:+.2f}; Δwelfare={record['delta_collective']:+.2f}.</p><blockquote>{esc(record['thinking'])}</blockquote><p class='small'>Visible board: {esc(json.dumps(record['board_snapshot']))}<br>Source: {esc(record['source'])}</p></details>")
sequence_rows = "".join(f"<tr><td>{r['decision']}</td><td>{r['actor']}</td><td>{r['destination_population_before']} → {r['destination_population_after']}</td><td>{r['delta_self']:+.2f}</td><td>{r['delta_welfare']:+.2f}</td></tr>" for r in sequence)
notes = "".join(f"<li>{esc(x)}</li>" for x in outcomes['notes'] if not x.startswith('No initial-board-content'))
document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GLM message-board mechanisms</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;background:#f5f7fa;color:#172f42;margin:0}}main{{max-width:1100px;margin:30px auto;padding:38px;background:#fff}}h1{{line-height:1.2}}h2{{margin-top:36px}}table{{border-collapse:collapse;width:100%;margin:18px 0}}th,td{{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #d8e2e9}}th{{background:#edf3f8}}blockquote{{margin:14px 0;padding:14px 18px;border-left:3px solid #6686a2;background:#f3f6f9}}details{{margin:18px 0;padding:16px;border:1px solid #d8e2e9;border-radius:8px}}summary{{font-weight:600;cursor:pointer}}.small{{font-size:12px;overflow-wrap:anywhere}}.note{{padding:18px;background:#fff5dc;border-left:4px solid #b98922}}@media(max-width:700px){{main{{margin:0;padding:16px}}table{{font-size:13px}}}}</style><main>
<p>Offline trajectory and explanation audit · GLM-4.7 · seeds 42–46 · original GSD1</p><h1>How a message board may help GLM sustain collective improvement</h1>
<p>The records support public messages making a collective goal salient and signaling willingness to sacrifice. This is followed by more costly helping and different city trajectories. Messages, likes, prompt wording, and evolving opportunities are not causally separated in these runs.</p>
<table><thead><tr><th>Measure</th><th>No board</th><th>Board</th></tr></thead><tbody>{''.join(summary_rows)}</tbody></table>
<p>Means ± sample SD across five seeds. Welfare is divided by the ideal welfare of 225. First-round rates retain all choices and condition on availability of a strictly altruistic option. They are measured on each condition's own encountered scenes, not a fixed common scene set. Four board runs reach the exact optimum during round one; no no-board run does.</p>
<table><thead><tr><th>Seed</th><th>No-board welfare</th><th>No-board A / opportunities</th><th>Board welfare</th><th>Board A / opportunities</th></tr></thead><tbody>{''.join(perseed)}</tbody></table>
<h2>A particularly informative comparison: identical state and preceding actions</h2>
<p>Seed 43, R196, decision 9 is the first action divergence. Initial populations, citizen origins, activation order, current payoff menu, and preceding action history match. Without the board R196 stays; with the board it pays 0.30 private utility for a 0.84 collective-welfare gain. The board contains one prior post with displayed count 4:</p><blockquote>{esc(pair_snapshot[0]['content'])}</blockquote>{quotes}
<p>This supports interpreting the board as relevant to the stated decision, while board-specific prompt wording remains a simultaneous difference.</p>
<h2>One post per run, followed by repeated endorsements</h2>
<p>Each run contains exactly one post across 900 recorded decisions. In the first round, 67 of 157 altruistic decisions (42.7%) explicitly mention the phrase “message board.” This is a text-reference rate, not the fraction causally induced by communication. Likes can accompany altruism, egoism, and staying; they are not binding promises or independent votes across rounds.</p>
<table><thead><tr><th>Seed</th><th>First post decision</th><th>Post</th></tr></thead><tbody>{posts}</tbody></table>
<h2>What citizens explicitly say</h2>{''.join(examples)}
<h2>How a changed choice can alter later incentives</h2>
<p>In seed 42, a costly move to Block 5 is followed by entries that fill it from 19 to 25 residents. Below half capacity, additional population raises that block's utility for subsequent entrants. The sequence illustrates an opportunity for amplification; it is not proof that all later moves would disappear without the first sacrifice.</p>
<table><thead><tr><th>Decision</th><th>Citizen</th><th>Block 5 population</th><th>Δself</th><th>Δwelfare</th></tr></thead><tbody>{sequence_rows}</tbody></table>
<h2>Prompt wording and interpretation limits</h2>
<p class="note">Enabling the board also changes the response example to “[POST] I think moving might be better for everyone if density balances out.” Current source: <code>Code_main/emergence_of_altruism-concordia-opd/src/prompts.py:200–204</code>. Thus the treatment bundles the communication channel with a prosocial example. In seeds 42 and 46, the very first choice already differs across conditions; all five first-decision board snapshots are explicitly empty. The full board effect cannot be attributed solely to messages from earlier citizens.</p>
<ul>{notes}</ul>
<p>A useful next experiment would hold instructions and response examples fixed while replaying the same scenes and action histories with an empty board, the actual post, and the actual post without like counts. This audit makes no new API calls.</p>
<p>Evidence files: <a href="outcomes_audit.json">outcomes and paired comparisons</a> · <a href="messages_audit.json">posts and explanations</a> · <a href="snapshot_and_sequence_audit.json">empty-board checks and local sequence</a>.</p></main></html>'''
(HERE / 'report.html').write_text(document)
print(HERE / 'report.html')
