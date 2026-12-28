"""Offline Qwen3-8B opportunity and sequence analysis. Never calls an LLM API.

Run with Python 3.10+; numpy and matplotlib are needed for the final report.
The primary comparable window is the first recorded round (225 decisions).
All decisions, including stays and zero-change moves, remain in welfare accounting.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics as st
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'qwen3_8b_no_board'
N = 225
EPS = 1e-9
CATS = ('altruistic', 'win_win', 'egoistic', 'lose_lose', 'zero', 'stay')
STRICT = CATS[:4]
TRACK = ('altruistic', 'win_win', 'egoistic')


def utility(n):
    return n / 25 if n <= 25 else 1.5 - n / 50


def welfare(p):
    return sum(n * utility(n) for n in p)


def category(ds, du):
    if abs(ds) <= EPS or abs(du) <= EPS:
        return 'zero'
    return ('win_win' if ds > 0 else 'altruistic') if du > 0 else ('egoistic' if ds > 0 else 'lose_lose')


@lru_cache(maxsize=None)
def menus(p):
    """Full legal movement menus, with stays added separately in choice baselines."""
    result = []
    for o, a in enumerate(p):
        choices = []
        if a:
            for t, b in enumerate(p):
                if t == o or b >= 50:
                    continue
                ds = utility(b + 1) - utility(a)
                du = (a - 1) * utility(a - 1) + (b + 1) * utility(b + 1) - a * utility(a) - b * utility(b)
                choices.append(dict(target=t, ds=ds, du=du, category=category(ds, du)))
        result.append(tuple(choices))
    return tuple(result)


def opportunity_effect(pre, post, origin):
    """Compare the same 224 nonacting citizens; their locations do not change."""
    before, after = menus(tuple(pre)), menus(tuple(post))
    weights = [n - (q == origin) for q, n in enumerate(pre)]
    assert sum(weights) == 224 and min(weights) >= 0
    out = {}
    for c in TRACK:
        created = removed = pair_created = pair_removed = 0
        mass_change = best_change = 0.0
        for q, w in enumerate(weights):
            if not w:
                continue
            b = {x['target']: x for x in before[q] if x['category'] == c}
            a = {x['target']: x for x in after[q] if x['category'] == c}
            created += w * bool(a and not b)
            removed += w * bool(b and not a)
            pair_created += w * len(a.keys() - b.keys())
            pair_removed += w * len(b.keys() - a.keys())
            # Positive private-gain mass is meaningful for WW and egoistic options.
            mass_change += w * (max([0.] + [x['ds'] for x in a.values()]) - max([0.] + [x['ds'] for x in b.values()]))
            best_b = max([0.] + [x['ds'] for x in before[q]])
            best_a = max([0.] + [x['ds'] for x in after[q]])
            best_change += w * (any(x['ds'] >= best_a - EPS for x in a.values()) - any(x['ds'] >= best_b - EPS for x in b.values()))
        out.update({f'{c}_created_people': created, f'{c}_removed_people': removed,
                    f'{c}_net_people': created - removed,
                    f'{c}_created_options': pair_created, f'{c}_removed_options': pair_removed,
                    f'{c}_private_gain_mass_change': mass_change / 224,
                    f'{c}_privately_best_people_change': best_change})
    return out


def moments(xs):
    xs = [float(x) for x in xs if x is not None]
    return dict(n=len(xs), mean=st.mean(xs) if xs else None, sd=st.stdev(xs) if len(xs)>1 else None)


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def event_row(e, run):
    rec = e['record']
    pre, post = e['pre'], e['post']
    o, t = int(rec['from_block']), int(rec['to_block'])
    ds, du = utility(post[t]) - utility(pre[o]), welfare(post) - welfare(pre)
    chosen = 'stay' if o == t else category(ds, du)
    logged = rec['context']['scenario_analysis']
    assert abs(logged['stay']['individual_reward'] - utility(pre[o])) < 1e-7
    assert abs(logged['stay']['system_total_reward'] - welfare(pre)) < 1e-7
    assert abs(logged['move']['individual_reward'] - utility(post[t])) < 1e-7
    assert abs(logged['move']['system_total_reward'] - welfare(post)) < 1e-7
    menu = menus(tuple(pre))[o]
    row = dict(seed=run['seed'], condition=run['condition'], run_id=f"{run['seed']}_{run['condition']}",
               global_index=e['global_index'], round=e['round'], within_round=e['within_round'], agent_id=e['agent_id'],
               source_block=o, destination_block=t, category=chosen, delta_self=ds, delta_welfare=du,
               welfare_before=welfare(pre), welfare_after=welfare(post), efficiency_after=welfare(post)/N,
               pre_populations=';'.join(map(str, pre)), post_populations=';'.join(map(str, post)),
               primary=e['round'] == 0, through_endpoint=e['round'] <= run['macro_evaluation_step'],
               source=run['source'], source_record=f"trajectories/{e['agent_id']}.json:round{e['round']}")
    strict_count = sum(x['category'] in STRICT for x in menu)
    for c in TRACK:
        choices = [x for x in menu if x['category'] == c]
        row[f'{c}_available'] = bool(choices)
        row[f'{c}_options'] = len(choices)
        row[f'{c}_uniform_strict'] = len(choices) / (strict_count + 1)
    sacrifices = [x for x in menu if x['category'] == 'altruistic']
    row['min_sacrifice_cost_benefit'] = min((-x['ds']/(x['du']-x['ds']) for x in sacrifices), default=None)
    row.update(opportunity_effect(pre, post, o))
    return row


def summarize_window(rows, run, window):
    out = dict(seed=run['seed'], condition=run['condition'], window=window, decisions=len(rows))
    for c in CATS:
        selected = [r for r in rows if r['category']==c]
        out[f'{c}_count'] = len(selected)
        out[f'{c}_welfare'] = sum(r['delta_welfare'] for r in selected)
    for c in TRACK:
        available = [r for r in rows if r[f'{c}_available']]
        out[f'{c}_exposure'] = len(available) / len(rows)
        out[f'{c}_uptake'] = sum(r['category']==c for r in available) / len(available) if available else None
        # Parallel strict-filter sensitivity replicates the main table's sample rule.
        retained = [r for r in rows if r['category'] != 'zero']
        strict_available = [r for r in retained if r[f'{c}_available']]
        out[f'{c}_exposure_strict'] = len(strict_available)/len(retained)
        out[f'{c}_uptake_strict'] = sum(r['category']==c for r in strict_available)/len(strict_available) if strict_available else None
        out[f'{c}_excess_strict'] = (out[f'{c}_uptake_strict'] - st.mean(r[f'{c}_uniform_strict'] for r in strict_available)) if strict_available else None
    out['net_welfare_gain'] = sum(r['delta_welfare'] for r in rows)
    out['efficiency_last'] = rows[-1]['efficiency_after']
    return out


def aggregate(rows, grouping, fields):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in grouping)
        groups.setdefault(key, []).append(r)
    return [{**dict(zip(grouping,key)), **{f: moments([r.get(f) for r in rs]) for f in fields}} for key,rs in groups.items()]


def main():
    from sequence_reconstruction import load_run
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / 'Code_modification/social_choice_export/conditional_probability_results.json'
    manifest = json.loads(manifest_path.read_text())
    sources = [r for r in manifest['runs'] if r['model']=='Qwen3-8B' and r['condition']=='Absent']
    assert len(sources) == 11
    all_events, audits, runs, window_rows, effects, downstream, direct_links, exclusions = [], [], [], [], [], [], [], []
    source_hashes = []
    for run in sources:
        path = ROOT / run['source']
        try:
            seq, audit = load_run(path, run['seed'])
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as error:
            exclusions.append(dict(seed=run['seed'],condition=run['condition'],source=run['source'],reason=str(error),error_type=type(error).__name__))
            print(f"QUARANTINED seed {run['seed']} / {run['condition']}: {type(error).__name__}",flush=True)
            continue
        if audit['source_sha256']!=run['source_sha256']:
            exclusions.append(dict(seed=run['seed'],condition=run['condition'],source=run['source'],reason='Source fingerprint differs from main-table manifest',expected_sha256=run['source_sha256'],actual_sha256=audit['source_sha256']))
            print(f"QUARANTINED seed {run['seed']} / {run['condition']}: fingerprint mismatch",flush=True)
            continue
        audits.append({**audit,'seed':run['seed'],'condition':run['condition']})
        rows = [event_row(e,run) for e in seq]
        assert len(rows)==run['decisions']
        assert len([r for r in rows if r['primary']])==225
        assert abs(sum(r['delta_welfare'] for r in rows) - (rows[-1]['welfare_after']-rows[0]['welfare_before']))<1e-7
        endpoint = [r for r in rows if r['through_endpoint']][-1]
        assert abs(endpoint['efficiency_after']-run['macro']['poa'])<1e-8
        assert list(map(int, endpoint['post_populations'].split(';')))==run['macro']['populations']
        # Exact consistency with existing behavioral summaries on its all-recorded sample.
        all_summary = summarize_window(rows, run, 'all_recorded')
        for c in TRACK:
            assert abs(all_summary[f'{c}_uptake_strict']-run['categories'][c]['conditional_rate'])<1e-10
        source_hashes.append(dict(source=run['source'], sha256=audit['source_sha256']))
        # An improving response may merely undo damage, rather than add net benefit.
        move_indices = [i for i,r in enumerate(rows) if r['category']!='stay']
        for p,i in enumerate(move_indices):
            nxt = rows[move_indices[p+1]] if p+1 < len(move_indices) else None
            rows[i]['next_move_index'] = nxt['global_index'] if nxt else None
            rows[i]['next_move_category'] = nxt['category'] if nxt else None
            rows[i]['next_move_reverses_state'] = bool(nxt and nxt['agent_id']!=rows[i]['agent_id'] and nxt['global_index']-i<=225 and nxt['post_populations']==rows[i]['pre_populations'])
            rows[i]['complete_225_followup'] = i+225 < len(rows)
            if not rows[i]['complete_225_followup'] or not nxt or nxt['agent_id']==rows[i]['agent_id'] or nxt['global_index']-i>225:
                continue
            assert rows[i]['post_populations']==nxt['pre_populations']
            root_pre=tuple(map(int,rows[i]['pre_populations'].split(';')))
            counterfactual=next((x for x in menus(root_pre)[nxt['source_block']] if x['target']==nxt['destination_block']), None)
            if counterfactual is None:
                cf_category,cf_ds,cf_du='unavailable',None,None
            else:
                cf_category,cf_ds,cf_du=counterfactual['category'],counterfactual['ds'],counterfactual['du']
            enabled=nxt['category']=='win_win' and cf_category!='win_win'
            strengthened=nxt['category']=='egoistic' and cf_ds is not None and nxt['delta_self']>cf_ds+EPS
            rows[i]['next_move_newly_win_win'] = enabled
            rows[i]['next_egoistic_move_private_gain_strengthened'] = strengthened
            direct_links.append(dict(seed=run['seed'],condition=run['condition'],initiator_index=i,
                                     initiator_round=rows[i]['round'],primary=rows[i]['primary'],
                                     initiator_agent=rows[i]['agent_id'],initiator_category=rows[i]['category'],
                                     initiator_delta_self=rows[i]['delta_self'],initiator_delta_welfare=rows[i]['delta_welfare'],
                                     initiator_from=rows[i]['source_block'],initiator_to=rows[i]['destination_block'],
                                     next_index=nxt['global_index'],lag_decisions=nxt['global_index']-i,
                                     next_agent=nxt['agent_id'],next_category=nxt['category'],
                                     next_from=nxt['source_block'],next_to=nxt['destination_block'],
                                     next_delta_self=nxt['delta_self'],next_delta_welfare=nxt['delta_welfare'],
                                     next_category_without_initiating_move=cf_category,
                                     next_delta_self_without_initiating_move=cf_ds,
                                     next_delta_welfare_without_initiating_move=cf_du,
                                     newly_win_win=enabled,egoistic_gain_strengthened=strengthened,
                                     population_reversal=rows[i]['next_move_reverses_state'],
                                     two_move_net_welfare=rows[i]['delta_welfare']+nxt['delta_welfare'],
                                     pre_populations=rows[i]['pre_populations'],intermediate_populations=rows[i]['post_populations'],
                                     final_populations=nxt['post_populations'],source=run['source']))
        terminal_menu = menus(tuple(seq[-1]['post']))
        endpoint_menu = menus(tuple(map(int,endpoint['post_populations'].split(';'))))
        max_dU = lambda ms: max([0.] + [x['du'] for m in ms for x in m])
        runs.append(dict(seed=run['seed'], condition=run['condition'], decisions=len(rows),
                         initial_efficiency=rows[0]['welfare_before']/N,
                         first_round_efficiency=rows[224]['efficiency_after'],
                         endpoint_round=run['macro_evaluation_step'], endpoint_efficiency=endpoint['efficiency_after'],
                         final_recorded_efficiency=rows[-1]['efficiency_after'], endpoint_populations=endpoint['post_populations'],
                         endpoint_best_unilateral_welfare_gain=max_dU(endpoint_menu),
                         final_best_unilateral_welfare_gain=max_dU(terminal_menu),
                         endpoint_at_optimum=abs(endpoint['efficiency_after']-1)<EPS,
                         alpha_first_round=run.get('alpha_fit',{}).get('alpha'),
                         endpoint_locally_trapped=endpoint['efficiency_after']<1-EPS and max_dU(endpoint_menu)<EPS,
                         source=run['source']))
        for name, selected in [('first_round',rows[:225]), ('through_endpoint',[r for r in rows if r['through_endpoint']]), ('all_recorded',rows)]:
            window_rows.append(summarize_window(selected,run,name))
            for c in CATS:
                initiators = [r for r in selected if r['category']==c]
                if not initiators:
                    continue
                item = dict(seed=run['seed'], condition=run['condition'], window=name, category=c, initiators=len(initiators),
                            next_move_reversal_rate=st.mean(r.get('next_move_reverses_state',False) for r in initiators) if c!='stay' and name=='first_round' else None,
                            next_move_newly_win_win_count=sum(r.get('next_move_newly_win_win',False) for r in initiators) if name=='first_round' else None,
                            next_egoistic_gain_strengthened_count=sum(r.get('next_egoistic_move_private_gain_strengthened',False) for r in initiators) if name=='first_round' else None)
                for field in ['delta_welfare',*[k for k in rows[0] if k.endswith(('_created_people','_removed_people','_net_people','_private_gain_mass_change','_privately_best_people_change'))]]:
                    item[field] = st.mean(r[field] for r in initiators)
                effects.append(item)
        for row in rows:
            if row['category']=='stay':
                continue
            i=row['global_index']
            if i+225>=len(rows):
                continue
            for h in (1,10,50,225):
                following=rows[i+1:i+h+1]
                assert len(following)==h
                downstream.append(dict(seed=run['seed'], condition=run['condition'], initiator_index=i,
                                       initiator_round=row['round'],primary=row['primary'],
                                       category=row['category'], horizon=h, initiator_welfare=row['delta_welfare'],
                                       win_win_created_people=row['win_win_created_people'],
                                       egoistic_created_people=row['egoistic_created_people'],
                                       following_welfare_change=sum(r['delta_welfare'] for r in following),
                                       following_other_citizens_welfare=sum(r['delta_welfare'] for r in following if r['agent_id']!=row['agent_id']),
                                       **{f'following_{c}_count':sum(r['category']==c for r in following) for c in CATS}))
        all_events.extend(rows)
        print(f"Analyzed seed {run['seed']} / {run['condition']}: {len(rows)} decisions",flush=True)
    fields=[k for k in window_rows[0] if k not in ('seed','condition','window')]
    effect_fields=[k for k in effects[0] if k not in ('seed','condition','window','category')]
    # First average initiators within each run; then equally weight runs with observations.
    downstream_run=[]
    grouped={}
    for r in downstream:
        grouped.setdefault((r['seed'],r['condition'],r['category'],r['horizon']),[]).append(r)
    for key,rs in grouped.items():
        d=dict(zip(('seed','condition','category','horizon'),key));d['initiators']=len(rs)
        for k in ('following_welfare_change','following_other_citizens_welfare',*[f'following_{c}_count' for c in CATS]):
            d[k]=st.mean(r[k] for r in rs)
        downstream_run.append(d)
    summaries=dict(model='Qwen3-8B', expected_runs=11, exclusions=exclusions, independent_runs_per_condition=dict(Counter(r['condition'] for r in runs)),
                   primary_window='First recorded round, 225 decisions in every run',
                   opportunity_population='Same 224 other citizens before/after focal move',
                   inference='Opportunity effects are exact mechanical comparisons; following behavior is descriptive, not causal amplification.',
                   sample_policy='All raw decisions, including zero-change moves and stays. Separate strict-filter sensitivities reproduce the main table.',
                   condition_summaries=aggregate(window_rows,['condition','window'],fields),
                   opportunity_effect_summaries=aggregate(effects,['condition','window','category'],effect_fields),
                   following_summaries=aggregate(downstream_run,['condition','category','horizon'],[k for k in downstream_run[0] if k not in ('seed','condition','category','horizon')]),
                   audits=audits, source_hashes=source_hashes,
                   manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                   validation=dict(total_decisions=len(all_events),run_count=len(runs),primary_decisions=len(runs)*225,
                                   checks=['source fingerprints match table','all candidate payoffs reconstructed','selected payoffs match logs','welfare telescopes','endpoint populations and welfare match table','strict conditional rates match table']))
    for name, data in [('events.csv',all_events),('runs.csv',runs),('run_windows.csv',window_rows),
                       ('opportunity_effects_by_run.csv',effects),('following_windows.csv',downstream),('following_by_run.csv',downstream_run),('direct_links.csv',direct_links)]:
        write_csv(name,data)
    (OUT/'summary.json').write_text(json.dumps(summaries,indent=2,ensure_ascii=False))
    (OUT/'order_audit.json').write_text(json.dumps(audits,indent=2,ensure_ascii=False))
    print(json.dumps(summaries['validation'],indent=2))


if __name__=='__main__':
    main()
