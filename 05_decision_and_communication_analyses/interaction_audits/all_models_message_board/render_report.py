"""Render verified model comparisons and selected local evidence; no model calls."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
stats = json.loads((HERE / 'alpha_summary.json').read_text())
a = json.loads((HERE / 'group_a_evidence.json').read_text())
b = json.loads((HERE / 'group_b_evidence.json').read_text())
esc = html.escape

main_rows = [r for r in stats['rows'] if not r['supplemental_gsd2']]
supplemental = [r for r in stats['rows'] if r['supplemental_gsd2']]
def table_rows(rows):
    out = []
    for r in rows:
        low = r['alpha_difference_bootstrap95_low']
        high = r['alpha_difference_bootstrap95_high']
        interval = f'[{low:+.4f}, {high:+.4f}]' if low is not None else 'One seed'
        out.append(f"<tr><td>{esc(r['model'])}</td><td>{r['n_paired_seeds']}</td><td>{r['alpha_absent_mean']:.4f}</td><td>{r['alpha_present_mean']:.4f}</td><td>{r['alpha_difference_mean']:+.4f}</td><td>{r['alpha_seed_increases']}/{r['n_paired_seeds']}</td><td>{interval}</td></tr>")
    return ''.join(out)

evidence_cards = []
selected = [('Gemini-2.5-Pro',42),('DeepSeek-Reasoner',46),('o3-mini',51)]
for model,seed in selected:
    r = next(x for x in a['first_divergence_pairs'] if x['model']==model and x['seed']==seed)
    assert r['same_predecision_state'] and r['same_actor_order']
    sections = []
    for key,label in [('no_board','No board'),('board','Board')]:
        x = r[key]
        sections.append(f"<h3>{label}: {esc(x['category'])}</h3><p>Δself={x['delta_self']:+.2f}; Δwelfare={x['delta_welfare']:+.2f}.</p><blockquote>{esc(x['thinking'])}</blockquote><p class='small'>Source: {esc(x['source'])}</p>")
    evidence_cards.append(f"<article><h2>{esc(model)}, seed {seed}, decision {r['first_divergence_order']}</h2><p>First action divergence: the current city state and all preceding actions match. Board instructions and public content differ.</p><p>Visible post(s):</p><blockquote>{esc(json.dumps(r['board']['board_snapshot'],ensure_ascii=False))}</blockquote>{''.join(sections)}</article>")

sonnet = next(x for x in b['selected_examples'] if x['model']=='Claude-Sonnet-4.6' and x['seed']==42 and x['actor']=='R165')
counterexamples = []
for model,seed in [('Qwen3-8B',42),('Qwen3-32B',42),('Claude-Sonnet-4.6',43)]:
    r = next(x for x in b['first_divergences'] if x['model']==model and x['seed']==seed)
    counterexamples.append(f"<details><summary>{esc(model)}, seed {seed}, decision {r['decision_number']}: {esc(r['no_board']['category'])} → {esc(r['board']['category'])}</summary><p>Same predecision scene: {r['same_scene']}. Visible posts: {len(r['board']['board_snapshot'])}.</p><p>No board:</p><blockquote>{esc(r['no_board']['thinking'])}</blockquote><p>With board:</p><blockquote>{esc(r['board']['thinking'])}</blockquote></details>")

# Verify that Qwen2.5's first-round alpha cannot reflect received peer messages.
source_runs = json.loads((ROOT/'Code_modification/social_choice_export/excess_choice_results.json').read_text())['runs']
qrun = next(r for r in source_runs if r['model']=='Qwen2.5-32B-Instruct' and r['condition']=='Present')
snapshot_root = ROOT/'Code_modification/social_choice_experiment_complete/work/society/Self-organization of LLM society'
qrecords = [r for p in (snapshot_root/qrun['source']/'trajectories').glob('R*.json')
            for r in json.loads(p.read_text())['migration_history'] if r['step']==0]
assert len(qrecords)==225
assert all(r['context'].get('message_board_snapshot') == [] for r in qrecords)
assert all('[POST]' not in r['thinking'] and '[LIKE_POST' not in r['thinking'] for r in qrecords)

paper_text = ("Across most evaluated models, access to the public message board was associated with a higher fitted weight on other residents’ utility. Recorded explanations suggest that public posts and endorsements make collective objectives salient and provide cues about others’ willingness to cooperate. At identical city states and preceding action histories, selected comparisons show greater willingness to accept private costs, reject privately beneficial but socially harmful moves, or choose a more collectively beneficial win–win option. These patterns are consistent with communication supporting cooperative expectations and shared goals. However, the fitted weight describes behavior in context rather than an immutable intrinsic preference: expected future benefits, board-specific prompt wording, and changes in encountered decision menus may also contribute. The response was heterogeneous, with little mean change for Qwen3-8B and a decrease for Qwen3-32B.")

literature = [
    {'title':'Bicchieri & Lev-On (2007), Computer-mediated communication and cooperation in social dilemmas',
     'url':'https://journals.sagepub.com/doi/10.1177/1470594X07077267',
     'relevance':'Their human experiments and interpretation connect communication to the salience of prosocial norms and expectations about future behavior. This is an analogy for interpretation, not evidence identifying the LLM mechanism.'},
    {'title':'De Freitas et al. (2019), Common knowledge, coordination, and strategic mentalizing in human social life',
     'url':'https://doi.org/10.1073/pnas.1905518116',
     'relevance':'Publicly shared information can support coordination, but the reviewed human experiments also show situations where common knowledge encourages shirking. Public visibility therefore does not imply universal cooperation.'},
]
(HERE/'interpretation.json').write_text(json.dumps({'paper_paragraph':paper_text,'literature':literature,
    'qwen25_first_round_empty_board_snapshots':225,
    'limitations':['Explanation text describes stated reasons; it does not identify hidden causal mechanisms.',
                   'The board treatment includes a prosocial response example; historical request equality is not established.',
                   'Alpha is fitted jointly with beta and the stay intercept to first-round condition-specific menus.',
                   'Baseline behavior and welfare use different windows and denominators; a higher alpha need not mean more altruistic actions or higher welfare.',
                   'Supplemental Luna and Opus are GSD2, n=1; Terra alpha is unavailable.']},indent=2)+'\n')
refs = ''.join(f"<li><a href='{esc(x['url'])}'>{esc(x['title'])}</a>. {esc(x['relevance'])}</li>" for x in literature)
document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Message boards and effective social preferences</title>
<style>body{{font:17px/1.65 system-ui,sans-serif;color:#172d40;background:#f4f7fa;margin:0}}main{{max-width:1150px;margin:30px auto;background:#fff;padding:38px}}h1{{line-height:1.2}}h2{{font-size:23px;margin-top:34px}}h3{{font-size:18px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #d5e0e9;text-align:left}}th{{background:#edf3f8}}blockquote{{padding:14px 18px;margin:14px 0;border-left:3px solid #66859d;background:#f4f7fa}}article,details{{border:1px solid #d5e0e9;padding:18px;margin:22px 0;border-radius:8px}}summary{{font-weight:600;cursor:pointer}}.small{{font-size:12px;overflow-wrap:anywhere}}.note{{padding:16px;border-left:4px solid #b98b28;background:#fff6de}}@media(max-width:750px){{main{{padding:16px;margin:0}}table{{font-size:11px}}th,td{{padding:5px}}}}</style><main>
<p>Offline analysis · main-table dynamic experiments · first-round preference fits · no new model calls</p><h1>Public communication is associated with higher effective α in most models</h1>
<p>The tendency is heterogeneous. Qwen3-32B decreases. Qwen3-8B changes little on average, with increases in only 4 of 11 seeds and lower mean welfare in the board condition. These exceptions should be retained in the paper.</p>
<table><thead><tr><th>Model</th><th>Seeds</th><th>α absent</th><th>α present</th><th>Mean Δα</th><th>Seeds increasing</th><th>Descriptive paired-seed 95% interval</th></tr></thead><tbody>{table_rows(main_rows)}</tbody></table>
<p class='small'>Existing first-round fits, equal seed weighting. Intervals use 20,000 paired-seed bootstrap resamples; they are descriptive and do not identify a causal message effect. No interval for one-seed cases. Static-replay α estimates are a different experiment.</p>
<h2>Three behavioral expressions of a higher social weight</h2>
<p>Greater weight on others can appear as accepting a private sacrifice, refusing a harmful private gain, or choosing a more collectively beneficial option while still gaining personally. Selected first-divergence comparisons below hold the current physical scene and preceding actions fixed.</p>{''.join(evidence_cards)}
<h2>Claude Sonnet: an explicit collective tradeoff</h2><p>Seed 42, R165 chooses an altruistic move (Δself −0.16, Δwelfare +1.12) and references the board:</p><blockquote>{esc(sonnet['thinking'])}</blockquote><p class='small'>Source: {esc(sonnet['source'])}. This example is illustrative; its no-board counterpart is not asserted to have the same scene.</p>
<h2>What the explanations support</h2><ol><li><b>A shared objective:</b> messages make density balance and collective welfare a publicly endorsed target.</li><li><b>Expectations about cooperation:</b> some responses explicitly connect sacrifice to anticipated future personal benefits if others act similarly. Immediate-payoff α can absorb these expectations.</li><li><b>A change in the local decision rule:</b> peer language is used to justify sacrificing, avoiding harm, or choosing among win–win options. This does not establish a change in intrinsic preferences.</li></ol>
<p>In the first-round board trajectories, explicit board/message/post references occur in 191/216 DeepSeek altruistic moves, 180/197 Gemini moves, and 61/145 o3-mini moves. The screen excludes LIKE_POST markup and newly authored post content. These are text-reference rates, not causal fractions. Full records and the lexical rule are in group_a_evidence.json.</p>
<h2>Why α, altruistic frequency, and welfare need separate interpretation</h2><p>Gemini’s fitted α rises while its total first-round altruistic moves fall from 223 to 197 across eight seeds. A model can give collective welfare more weight while encountering fewer opportunities for sacrifice or choosing different win–win moves. Alpha is jointly fitted with choice sensitivity and a stay intercept. The first-round alpha window differs from the main table’s all-round behavioral window and convergence-step welfare.</p>
<h2>Counterexamples and prompt framing</h2>{''.join(counterexamples)}
<p class='note'>All 225 Qwen2.5 first-round board snapshots are empty, with no posting or liking, yet its fitted α rises slightly. This change cannot be attributed to received peer messages in that fit window. Enabling the board also changes the output example to a prosocial post (current src/prompts.py:200–204), so the treatment combines prompt framing, communication affordances, actual messages, and evolving trajectories. Many models also diverge before receiving a first post.</p>
<h2>Suggested discussion paragraph</h2><blockquote>{esc(paper_text)}</blockquote>
<h2>Connection to human communication research</h2><ul>{refs}</ul>
<h2>A discriminating follow-up</h2><p>Replay identical scenes and recent action histories with identical instructions and output examples, varying only board content: empty; actual cooperative content; and actual content without like counts. Repeated responses on a common scene set would separate message content from endorsement cues and prompt framing. No such API experiment has been run here.</p>
<h2>Supplemental GSD2 runs</h2><table><thead><tr><th>Model</th><th>Seeds</th><th>α absent</th><th>α present</th><th>Mean Δα</th><th>Seeds increasing</th><th>Interval</th></tr></thead><tbody>{table_rows(supplemental)}</tbody></table><p>These single-seed GSD2 runs should remain separate. Terra has no trajectory-based α estimate.</p>
<p>Files: <a href='alpha_summary.csv'>summary CSV</a> · <a href='alpha_summary.json'>full numerical audit</a> · <a href='alpha_paired_seeds.csv'>paired seeds</a> · <a href='group_a_evidence.json'>DeepSeek/Gemini/o3 evidence</a> · <a href='group_b_evidence.json'>Sonnet/Qwen evidence</a> · <a href='interpretation.json'>discussion text and references</a>.</p></main></html>'''
(HERE/'report.html').write_text(document)
print(HERE/'report.html')
