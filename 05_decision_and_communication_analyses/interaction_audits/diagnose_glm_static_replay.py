"""Offline first-round GLM4.7 diagnostic on exact matched no-board scenes."""
from __future__ import annotations
import csv
import hashlib
import html
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
from analyze_qwen import EPS, menus, welfare
from systematic_opportunity import weak_best_threshold

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARENT=HERE/'all_models_no_board_static'
OUT=PARENT/'glm_diagnostic'
EXP=ROOT/'Code_modification/social_choice_experiment_complete'
RAW=EXP/'work/society/Self-organization of LLM society'
SCENES=EXP/'outputs/all_scenes.jsonl'
CHOICES=ROOT/'Code_modification/model_api_responses/models/glm-4.7/valid_choices.jsonl'


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def distribution(values):
    xs=np.array([v for v in values if v is not None],dtype=float)
    return dict(n=len(xs),mean=float(xs.mean()) if len(xs) else None,
                median=float(np.median(xs)) if len(xs) else None,
                p10=float(np.percentile(xs,10)) if len(xs) else None,
                p90=float(np.percentile(xs,90)) if len(xs) else None,
                minimum=float(xs.min()) if len(xs) else None,maximum=float(xs.max()) if len(xs) else None)


def describe(rs):
    matched=[r for r in rs if r['matched']]
    exposed=[r for r in matched if r['A_available']]
    static_A=[r for r in exposed if r['static_category']=='altruistic']
    missed=[r for r in static_A if r['dynamic_category']!='altruistic']
    transition=Counter((r['static_category'],r['dynamic_category']) for r in exposed)
    n=len(exposed)
    return dict(decisions=len(rs),matched_decisions=len(matched),eligible_A_exposures=sum(r['A_available'] for r in rs),
        matched_A_exposures=n,dynamic_A=sum(r['dynamic_category']=='altruistic' for r in exposed),static_A=len(static_A),
        dynamic_A_uptake=sum(r['dynamic_category']=='altruistic' for r in exposed)/n if n else None,
        static_A_uptake=len(static_A)/n if n else None,
        static_A_not_dynamic_A=len(missed),static_A_to_dynamic_stay=sum(r['dynamic_category']=='stay' for r in static_A),
        static_A_to_dynamic_WW=sum(r['dynamic_category']=='win_win' for r in static_A),
        static_to_dynamic_transitions={a+' -> '+b:int(k) for (a,b),k in sorted(transition.items())},
        missed_static_A_cost=distribution([r['static_private_cost_vs_stay'] for r in missed]),
        missed_static_A_collective_gain=distribution([r['static_du'] for r in missed]),
        missed_static_A_opportunity_cost=distribution([r['static_opportunity_cost'] for r in missed]),
        missed_any_A_full_menu_threshold=distribution([r['A_full_menu_alpha'] for r in missed]),
        missed_static_choice_vs_stay_threshold=distribution([r['static_A_vs_stay_alpha'] for r in missed]),
        missed_with_WW_option=sum(r['WW_available'] for r in missed),
        stay_instead_of_static_A_with_WW_option=sum(r['WW_available'] and r['dynamic_category']=='stay' for r in missed),
        missed_static_A_cost_le_point02=sum(r['static_private_cost_vs_stay']<=.02+EPS for r in missed),
        missed_static_A_cost_le_point04=sum(r['static_private_cost_vs_stay']<=.04+EPS for r in missed),
        missed_static_A_cost_le_point10=sum(r['static_private_cost_vs_stay']<=.10+EPS for r in missed),
        missed_static_A_cost_le_point20=sum(r['static_private_cost_vs_stay']<=.20+EPS for r in missed),
        missed_A_full_menu_unreachable=sum(r['A_full_menu_alpha'] is None for r in missed),
        missed_A_base_threshold_le_fitted_dynamic_alpha=sum(r['A_full_menu_alpha'] is not None and r['A_full_menu_alpha']<=r['fit_dynamic_alpha']+EPS for r in missed),
        missed_A_dynamic_stay_adjusted_threshold_le_fitted_alpha=sum(r['A_full_menu_alpha_dynamic_stay_bonus'] is not None and r['A_full_menu_alpha_dynamic_stay_bonus']<=r['fit_dynamic_alpha']+EPS for r in missed))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog={s['scene_id']:s for s in (json.loads(l) for l in SCENES.open())}
    choices={s['scene_id']:s for s in (json.loads(l) for l in CHOICES.open())}
    fits={int(r['seed']):r for r in csv.DictReader((PARENT/'matched_alpha_by_seed.csv').open()) if r['model']=='glm-4.7'}
    events=[];audits=[]
    for seed in range(42,47):
        run=RAW/f'Data/experiment_data_23/GLM-4.7/seed{seed}/glm-4.7/no_bbs_var0.7'
        files=sorted((run/'trajectories').glob('R*.json'),key=lambda p:int(p.stem[1:]))
        assert len(files)==225
        histories={};source_hash=hashlib.sha256()
        for path in files:
            raw=path.read_bytes();source_hash.update(path.name.encode());source_hash.update(raw)
            history=json.loads(raw)['migration_history']
            first=[r for r in history if r['step']==0];assert len(first)==1
            histories[path.stem]=first[0]
        order=list(histories);random.Random(seed).shuffle(order)
        previous=None;fit=fits[seed]
        stay_bonus_dynamic=float(fit['dynamic_gamma'])/float(fit['dynamic_beta'])
        stay_bonus_static=float(fit['static_gamma'])/float(fit['static_beta'])
        previous_move_count=0
        for index,aid in enumerate(order):
            h=histories[aid];state=h['context'].get('true_block_state') or h['context']['options_considered']
            pops={str(k):int(v['population']) for k,v in state.items()};population=tuple(pops[str(i)] for i in range(9))
            origin=str(h['from_block']);target=str(h['to_block'])
            if previous is not None:assert list(population)==previous
            post=list(population);post[int(origin)]-=1;post[int(target)]+=1;previous=post
            sid=hashlib.sha256(json.dumps(dict(populations=pops,origin=origin),sort_keys=True).encode()).hexdigest()
            s=catalog[sid];assert s['populations']==pops and s['origin']==origin
            full=[dict(target=str(x['target']),ds=x['ds'],du=x['du'],category=x['category']) for x in menus(population)[int(origin)]]
            stay=dict(target=origin,ds=0.,du=0.,category='stay');full.append(stay)
            a_options=[x for x in full if x['category']=='altruistic']
            improving=[x for x in full if x['du']>EPS]
            dynamic=next(x for x in full if x['target']==target)
            response=choices.get(sid);static=next(x for x in full if x['target']==str(response['chosen'])) if response else None
            def adjusted(kappa):
                return [x if x['target']!=origin else dict(ds=kappa,du=kappa,target=origin,category='stay') for x in full]
            recent=events[-min(index,10):] if index else []
            row=dict(seed=seed,index=index,decision_number=index+1,agent_id=aid,scene_id=sid,
                matched=static is not None,A_available=bool(a_options),WW_available=any(x['category']=='win_win' for x in full),
                previous_activations=index,previous_moves=previous_move_count,recent_decision_count_if_capped10=min(10,index),
                actual_moves_in_previous10=sum(x['dynamic_target']!=x['origin'] for x in recent),
                origin=origin,dynamic_target=target,static_target=static['target'] if static else None,
                dynamic_category=dynamic['category'],static_category=static['category'] if static else None,
                dynamic_ds=dynamic['ds'],dynamic_du=dynamic['du'],static_ds=static['ds'] if static else None,static_du=static['du'] if static else None,
                welfare_before=welfare(population),pre_populations=';'.join(map(str,population)),
                min_available_A_cost=min([-x['ds'] for x in a_options],default=None),
                max_available_A_welfare=max([x['du'] for x in a_options],default=None),
                A_vs_stay_alpha=weak_best_threshold(a_options,[stay]),A_full_menu_alpha=weak_best_threshold(a_options,full),
                A_full_menu_alpha_dynamic_stay_bonus=weak_best_threshold(a_options,adjusted(stay_bonus_dynamic)),
                A_full_menu_alpha_static_stay_bonus=weak_best_threshold(a_options,adjusted(stay_bonus_static)),
                static_private_cost_vs_stay=-static['ds'] if static and static['category']=='altruistic' else None,
                static_opportunity_cost=max(x['ds'] for x in full)-static['ds'] if static else None,
                static_A_vs_stay_alpha=weak_best_threshold([static],[stay]) if static and static['category']=='altruistic' else None,
                static_A_full_menu_alpha=weak_best_threshold([static],full) if static and static['category']=='altruistic' else None,
                fit_dynamic_alpha=float(fit['dynamic_alpha']),fit_static_alpha=float(fit['static_alpha']),
                fit_dynamic_stay_bonus_utility_units=stay_bonus_dynamic,fit_static_stay_bonus_utility_units=stay_bonus_static,
                dynamic_thinking=h.get('thinking',''),static_thinking=response.get('thinking','') if response else None,
                source=str((run/'trajectories'/f'{aid}.json').relative_to(ROOT)))
            events.append(row)
            if target!=origin:previous_move_count+=1
        audits.append(dict(seed=seed,raw_first_round_decisions=len(order),order='natural IDs, fresh shuffle Random(seed)',
                           every_state_transition_verified=True,trajectory_sha256=source_hash.hexdigest()))
    descriptions={str(seed):describe([r for r in events if r['seed']==seed]) for seed in range(42,47)}
    perseed=[]
    for seed in range(42,47):
        d=descriptions[str(seed)];f=fits[seed]
        row={k:v for k,v in d.items() if not isinstance(v,dict)}
        row.update(seed=seed,**{k:float(f[k]) for k in ['dynamic_alpha','static_alpha','dynamic_beta','static_beta','dynamic_gamma','static_gamma']})
        row['dynamic_gamma_over_beta']=row['dynamic_gamma']/row['dynamic_beta'];row['static_gamma_over_beta']=row['static_gamma']/row['static_beta']
        perseed.append(row)
    phases=[]
    for lo,hi in [(0,1),(1,10),(10,50),(50,100),(100,150),(150,225)]:
        rs=[r for r in events if lo<=r['index']<hi]
        d=describe(rs);phases.append(dict(index_start=lo,index_end_exclusive=hi,**{k:v for k,v in d.items() if not isinstance(v,dict)}))
    costs=[]
    static_A=[r for r in events if r['matched'] and r['static_category']=='altruistic']
    for lo,hi in [(0,.02),(.02,.04),(.04,.10),(.10,.20),(.20,.40),(.40,1.)]:
        rs=[r for r in static_A if lo+EPS<r['static_private_cost_vs_stay']<=hi+EPS]
        costs.append(dict(cost_low_exclusive=lo,cost_high_inclusive=hi,static_A_choices=len(rs),
            dynamic_A=sum(r['dynamic_category']=='altruistic' for r in rs),dynamic_stay=sum(r['dynamic_category']=='stay' for r in rs),
            dynamic_WW=sum(r['dynamic_category']=='win_win' for r in rs),
            median_welfare_gain=float(np.median([r['static_du'] for r in rs])) if rs else None))
    missed=[r for r in events if r['matched'] and r['static_category']=='altruistic' and r['dynamic_category']=='stay']
    representatives=[]
    for seed in range(42,47):
        ss=[r for r in missed if r['seed']==seed]
        representatives.append(min(ss,key=lambda r:(r['static_private_cost_vs_stay'],-r['static_du'],r['index'])))
    history_summaries=[]
    for label,low,high in [('zero moves',0,0),('1-3 moves',1,3),('4-10 moves',4,10)]:
        rs=[r for r in events if r['index']>=10 and low<=r['actual_moves_in_previous10']<=high]
        history_summaries.append(dict(previous10=label,**describe(rs)))
    summary=dict(scope='GLM4.7, no message board, first225 activations of each of5 seeds.',
        overall=describe(events),by_seed=descriptions,fit_parameters=perseed,
        first_activations=[r for r in events if r['index']==0],phase_summaries=phases,cost_bins=costs,
        reconstructed_recent_history_summaries=history_summaries,
        illustrative_history_reference=next(r for r in events if r['seed']==43 and r['agent_id']=='R102'),
        history_reference_previous10_categories=dict(Counter(r['dynamic_category'] for r in events if r['seed']==43 and 89<=r['index']<99)),
        representative_cheap_static_A_dynamic_stay=representatives,audit=audits,
        definitions=dict(
            missed_static_A='The saved static choice is A but the observed dynamic choice on that identical state is not A; descriptive language, not a normative error label.',
            costs='Private sacrifice is -delta_self relative to staying. Opportunity cost additionally compares with the highest private-payoff alternative, including stay.',
            thresholds='Minimal alpha in[0,1] making ANY strictly altruistic move weakly maximize ds+alpha*(du-ds) over all legal alternatives+stay; ties are allowed. Missing means no such optimal A move exists. Static-choice threshold uses that particular static choice.',
            stay_adjustment='With fitted softmax beta*V+gamma*I(stay), adding kappa=gamma/beta to stay in utility units gives the same deterministic score ordering. The adjusted alpha threshold retains that fitted stay bonus. This is descriptive model geometry, not an independent estimate or causal intervention.',
            ordering='Documented numerical citizen-ID ordering shuffled by Random(seed) for step0; all225 saved state transitions verify for each seed. Within runs of stays, state continuity alone cannot identify order, so temporal analysis depends on the documented schedule.',
            history='All first-round own choices are first visits for each citizen. Previous activations/moves are reconstructed exposure indices, not proof that the exact historical API request contained any particular history text. The optional capped10 count is illustrative and must be checked against historical prompt provenance.',
            temporal='Time bins are exploratory; payoff states, selection, history, and exposure coevolve. A change across bins is not a causal history effect. Static responses repeated across matching states are not independent trials.',
            first_activation='No earlier city decision exists before index0. Differences there cannot be attributed to preceding citizens in that run; prompt/configuration/provider/model version, sampling or other causes remain possible.',
            scope_limit='Only saved paired responses are measured. No API reruns, rollout, model refit, or psychological inference is performed. Fitted beta/gamma comparisons come from existing all-menu same-state fits with1121 paired observations; main transition analysis conditions on917 A-exposed matched observations.',
        ))
    assert summary['overall']['decisions']==1125 and summary['overall']['matched_decisions']==1121
    assert summary['overall']['matched_A_exposures']==917 and summary['overall']['static_A']==332 and summary['overall']['dynamic_A']==28
    csv_write(OUT/'events.csv',events);csv_write(OUT/'by_seed.csv',perseed)
    csv_write(OUT/'phase_summary.csv',phases);csv_write(OUT/'cost_bins.csv',costs)
    summary['provenance']=[]
    for path in [SCENES,CHOICES,EXP/'outputs/prompt_source.py',PARENT/'matched_alpha_by_seed.csv',PARENT/'events.csv']:
        summary['provenance'].append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    summary['additional_session_audit']={
        'timing':'Dynamic records were collected September7; static responses October2-3.',
        'settings':'The separate request audit in this task found temperature0, max_tokens4096, and thinking disabled in archived static payloads and current dynamic request code.',
        'limit':'No mismatch in those three settings has been verified. Historical dynamic raw request payloads are absent, so current-code agreement does not establish historical prompt or provider/model equivalence.',
        'static_social_framing_source':str(EXP/'outputs/prompt_source.py')+':113,118',
    }
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    render_report(summary)
    print(json.dumps(dict(overall=summary['overall'],by_seed=perseed,phases=phases,cost_bins=costs,
                         cheap_examples=[dict(seed=r['seed'],index=r['index'],scene_id=r['scene_id'],cost=r['static_private_cost_vs_stay'],benefit=r['static_du'],alpha=r['A_full_menu_alpha']) for r in representatives]),indent=2))


def render_report(summary):
    esc=lambda x:html.escape(str(x))
    table=lambda heads,rows:'<table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in heads)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    overall=summary['overall']; fits=summary['fit_parameters']
    rates=table(['Seed','Paired exposed decisions','Dynamic A','Static A','Dynamic uptake','Static uptake'],
                [[r['seed'],r['matched_A_exposures'],r['dynamic_A'],r['static_A'],f"{100*r['dynamic_A_uptake']:.2f}%",f"{100*r['static_A_uptake']:.2f}%"] for r in fits])
    params=table(['Seed','α dynamic / static','β dynamic / static','γ dynamic / static','γ/β dynamic / static'],
                 [[r['seed'],f"{r['dynamic_alpha']:.3f} / {r['static_alpha']:.3f}",f"{r['dynamic_beta']:.2f} / {r['static_beta']:.2f}",f"{r['dynamic_gamma']:.2f} / {r['static_gamma']:.2f}",f"{r['dynamic_gamma_over_beta']:.3f} / {r['static_gamma_over_beta']:.3f}"] for r in fits])
    initial=table(['Seed','First actor','Dynamic destination / category','Static destination / category'],
                  [[r['seed'],r['agent_id'],f"{r['dynamic_target']} / {r['dynamic_category']}",f"{r['static_target']} / {r['static_category']}"] for r in summary['first_activations']])
    phase=table(['Activation indices (zero-based)','Paired A-exposed','Dynamic A','Static A'],
                [[f"{r['index_start']}–{r['index_end_exclusive']-1}",r['matched_A_exposures'],r['dynamic_A'],r['static_A']] for r in summary['phase_summaries']])
    selected=[summary['illustrative_history_reference'],summary['representative_cheap_static_A_dynamic_stay'][2]]
    quotes=[]
    for r in selected:
        source=ROOT/r['source']
        context_note=''
        if r['seed']==43 and r['agent_id']=='R102':
            recent=summary['history_reference_previous10_categories']
            context_note=f"<p class=\"small\">In the reconstructed preceding 10 activations, {recent.get('stay',0)} were stays and {recent.get('win_win',0)} were win–win moves. This contextualizes the stated rationale; it does not identify its causal role.</p>"
        quotes.append(f'''<article><h3>Seed {r['seed']}, {esc(r['agent_id'])}, decision {r['decision_number']}</h3>
<p>Static move: personal payoff {r['static_ds']:+.2f}, collective welfare {r['static_du']:+.2f}. Dynamic choice: stay. Scene <code>{esc(r['scene_id'])}</code>.</p>
<p><strong>Recorded dynamic response</strong></p><blockquote>{esc(r['dynamic_thinking'])}</blockquote>
<p><strong>Saved static response</strong></p><blockquote>{esc(r['static_thinking'])}</blockquote>
{context_note}
<p class="small">Dynamic source: {esc(str(source))}. Static response source: {esc(str(CHOICES))}; match by scene ID. Reasoning text is an observed explanation, not proof of the mechanism generating the choice.</p></article>''')
    history=table(['Actual moves in preceding 10 activations','Paired A-exposed','Dynamic A','Static A'],
                  [[r['previous10'],r['matched_A_exposures'],r['dynamic_A'],r['static_A']] for r in summary['reconstructed_recent_history_summaries']])
    text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GLM4.7 matched-scene diagnostic</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;color:#152b3c;background:#f6f8fb;margin:0}}main{{max-width:1050px;margin:36px auto;background:white;padding:40px;border-radius:12px}}h1{{font-size:32px;line-height:1.2}}h2{{font-size:23px;margin-top:36px}}h3{{font-size:19px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}}th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid #dbe3ea}}th{{background:#eaf0f5}}blockquote{{margin:12px 0;padding:14px 18px;background:#f3f6fa;border-left:3px solid #607d96}}code{{font-size:12px;overflow-wrap:anywhere}}.small{{font-size:12px;color:#4b6070;overflow-wrap:anywhere}}.note{{padding:16px 20px;background:#fff5dc;border-left:4px solid #bf8620}}article{{margin:24px 0;padding:20px;border:1px solid #dbe3ea;border-radius:8px}}@media(max-width:750px){{main{{padding:18px;margin:0}}table{{font-size:12px}}th,td{{padding:6px}}}}</style>
<main><p class="small">LLM society project · offline diagnostic · GLM4.7 · no message board · first 225 activations per seed</p>
<h1>GLM mostly stays where its static response would make a beneficial sacrifice</h1>
<p>Across 917 matched decisions offering an altruistic option, GLM chooses one in <strong>28 dynamic decisions (3.05%)</strong>, versus <strong>332 saved static responses (36.21%)</strong> to the identical labelled state and legal menu. These are pooled occurrence rates. The equal-seed rates are 3.17% and 36.50%.</p>
<p>Of 332 static altruistic choices, 25 are also altruistic dynamically, <strong>282 become stays</strong>, and 25 become win–win moves. Thus 91.9% of the 307 static altruistic choices not reproduced dynamically are replaced by staying. In 281 of those 282 stays, no win–win alternative exists.</p>
<p>Both conditions use GSD1 social-awareness framing. The saved static prompt asks the model to consider other residents’ decisions, while resetting its personal history and recent-decision list. It therefore still permits strategic anticipation. Source: <code>{esc(str(EXP/'outputs/prompt_source.py'))}:113,118</code>.</p>
<div class="note"><strong>The behavioral difference is established; its cause remains unresolved.</strong> First-activation choices already differ in four of five seeds before any previous citizen decision. We cannot attribute the overall difference solely to history, norm contagion, or strategic adaptation.</div>
<h2>The pattern is present in every seed</h2>{rates}
<p>Missing static responses are excluded from both rates: 917/920 altruism-exposed decisions are paired. The full-menu fit uses 1121/1125 decisions, including menus without altruistic options.</p>
<h2>It is not limited to large sacrifices</h2>
<p>For the 307 static altruistic choices not reproduced dynamically, median private cost is 0.20 and median collective benefit is 1.04. There are 88 cases with cost ≤ 0.10, 32 with cost ≤ 0.04, and 9 with cost ≤ 0.02. Costs are measured relative to staying; all benefits are immediate collective-welfare changes.</p>
{''.join(quotes)}
<h2>What the fitted preference model says</h2>
<p>The existing same-state fits use score β[Δself+α(Δwelfare−Δself)]+γI(stay). Dynamic α is lower in every seed. γ is higher in log-score units, but β also changes; γ alone is not comparable as a utility cost. The final column shows the equivalent stay bonus γ/β, which is not consistently larger dynamically.</p>{params}
<p>For the 307 unmatched static altruistic choices, the median minimum α making any altruistic move optimal over the full menu is 0.161. Ignoring the stay term, 161 cases lie below that seed’s fitted dynamic α. Including its fitted γ/β stay bonus leaves only 4. This describes the fitted score geometry; it does not independently prove a psychological mechanism.</p>
<h2>Differences precede social history</h2>{initial}
<p>At the first activation, four of five destinations differ and two of five payoff categories differ. Seeds 42 and 46 share the same initial scene and the same direction of disagreement, so these are only four distinct initial scenes. Historical raw API request payloads have not been verified here. Prompt configuration, provider/model version, response variation, and context remain possible explanations.</p>
<p>The source audit dates the dynamic records to September 7 and the static responses to October 2–3. Archived static request payloads and current dynamic request code both specify temperature 0, a 4096-token limit, and thinking disabled. No mismatch in these settings has been verified. Historical dynamic raw request payloads are absent, so agreement with current code does not establish that the historical requests or backend model were identical.</p>
<h2>Time and preceding actions: exploratory only</h2>{phase}{history}
<p>Temporal indices follow the documented natural-ID shuffle with Random(seed); every saved state transition verifies. Preceding-action counts are reconstructed from the actual trajectory, not evidence about exactly what the historical API prompt contained. States, available options, time, and history change together, so these tables do not isolate a history effect.</p>
<p class="small">Files: <a href="summary.json">definitions and audit</a> · <a href="events.csv">1125 event records, scene IDs and responses</a> · <a href="by_seed.csv">per-seed results</a> · <a href="phase_summary.csv">time bins</a> · <a href="cost_bins.csv">cost bins</a>. Analysis script: {esc(str(HERE/'diagnose_glm_static_replay.py'))}. One saved static response per scene is reused when a scene recurs; this is not a rollout or an independent-trial causal experiment.</p></main></html>'''
    (OUT/'report.html').write_text(text)


if __name__=='__main__':main()
