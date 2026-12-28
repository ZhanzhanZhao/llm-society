"""Independent trajectory replay, hierarchical aggregation and standalone report."""
import gzip
import html
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from core import HERE, ROOT, N, Q, H, U, dump, macro, sha
sys.path.insert(0,str(ROOT/'Code_modification/social_choice_export'))
from conditional_probability import GROUPS, STRICT_CATEGORIES, ZERO_POLICY, categories, classify, moments


def audit_run(run, cases):
    """Rebuild states and metrics from raw logs using the existing LLM classifier."""
    case=cases[run['evaluation_seed']]
    locations=dict(zip(case['agent_ids'],case['locations']))
    pop=np.bincount(list(locations.values()),minlength=Q)
    path=HERE/run['raw_trajectory']
    assert sha(path)==run['raw_sha256']
    stats={g:dict(opportunities=0,selected=0,uniform_baseline_sum=0.) for g in GROUPS}
    excluded=Counter();choices=Counter();seen=set();n=0;round_states={}
    with gzip.open(path,'rt') as stream:
        for line in stream:
            e=json.loads(line);n+=1
            key=(e['round'],e['agent_id']);assert key not in seen;seen.add(key)
            origin,target=int(e['from_block']),int(e['to_block'])
            assert locations[e['agent_id']]==origin
            assert pop.tolist()==e['pre_population']
            expected_menu=[str(k) for k in range(Q) if k==origin or pop[k]<H]
            assert expected_menu==e['available_targets']
            assert e['intended_target']==e['actual_target']==e['to_block'] and not e['forced_reassignment']
            assert str(target) in expected_menu
            assert abs(sum(e['policy_probabilities'])-1)<1e-6
            assert e['policy_probabilities'][target]>0
            for k in range(Q):
                if str(k) not in expected_menu:assert e['policy_probabilities'][k]==0
            context={'options_considered':{str(k):{'population':int(v)} for k,v in enumerate(pop)}}
            menu=categories(dict(context=context,from_block=origin))
            selected='Stay' if origin==target else menu[str(target)]
            assert selected==e['action_type']
            welfare=float(pop@U[pop]);own=float(U[pop[origin]])
            for c in e['candidates']:
                k=int(c['target']);counter=pop.copy();counter[origin]-=1;counter[k]+=1
                assert abs(c['delta_self']-(U[counter[k]]-own))<1e-9
                assert abs(c['delta_system']-(counter@U[counter]-welfare))<1e-8
            pop[origin]-=1;pop[target]+=1;locations[e['agent_id']]=target
            assert pop.tolist()==e['post_population'] and sum(pop)==N and pop.max()<=H
            assert abs(e['learning_reward']-U[pop[target]])<1e-8 and e['penalty']==0
            choices[selected]+=1
            round_states[e['round']]=pop.copy()
            if selected!='Stay' and selected not in STRICT_CATEGORIES:
                excluded[selected]+=1
                continue
            counts=Counter(v for v in menu.values() if v in STRICT_CATEGORIES)
            for g,members in GROUPS.items():
                k=sum(counts[c] for c in members)
                if k:
                    stats[g]['opportunities']+=1
                    stats[g]['selected']+=int(selected in members)
                    stats[g]['uniform_baseline_sum']+=k/(sum(counts.values())+1)
    assert n==run['decisions']==run['recorded_rounds']*N
    assert dict(choices)==run['chosen_categories'] and dict(excluded)==run['excluded_categories']
    for g,s in stats.items():
        for key,value in s.items():assert math.isclose(value,run['categories'][g][key],abs_tol=1e-8)
    m=macro(round_states[run['macro_evaluation_step']])
    expected_macro = run['macro']
    assert m.keys() == expected_macro.keys()
    assert m['populations'] == expected_macro['populations']
    for metric in m.keys() - {'populations'}:
        assert math.isclose(m[metric], expected_macro[metric], rel_tol=0, abs_tol=1e-12), metric
    f=run['alpha_fit'];assert f['n_decisions']==N and f['optimizer_success']
    # SLSQP's linear constraints have floating-point tolerance. Keep the raw
    # estimate, permit only roundoff-sized violations, and bound summary values.
    if f['alpha'] is not None:assert -1e-9<=f['alpha']<=1+1e-9 and f['identified']
    return n


def mean_defined(values):
    v=[x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def seed_summary(seed,runs):
    fits=[r['alpha_fit'] for r in runs]
    alpha=[min(1.,max(0.,f['alpha'])) if f['alpha'] is not None else None for f in fits]
    return dict(training_seed=seed,n_evaluations=len(runs),
                macro={k:float(np.mean([r['macro'][k] for r in runs])) for k in ['poa','gpop']},
                final_macro={k:float(np.mean([r['final_macro'][k] for r in runs])) for k in ['poa','gpop']},
                mean_private_reward=float(np.mean([r['mean_private_reward'] for r in runs])),
                alpha=mean_defined(alpha),alpha_identified_evaluations=sum(a is not None for a in alpha),
                alpha_unidentified_evaluations=sum(a is None for a in alpha),
                alpha_boundary_evaluations=sum(f['alpha'] is not None and f['alpha_on_boundary'] for f in fits),
                nuisance_boundary_evaluations=sum(f['nuisance_on_boundary'] for f in fits),
                mean_beta=mean_defined([f['beta'] for f in fits]),mean_gamma=mean_defined([f['gamma_stay'] for f in fits]),
                categories={g:{field:mean_defined([r['categories'][g][field] for r in runs])
                               for field in ['conditional_rate','uniform_baseline_mean','excess_rate']} for g in GROUPS},
                opportunities={g:sum(r['categories'][g]['opportunities'] for r in runs) for g in GROUPS},
                decisions=sum(r['decisions'] for r in runs),
                behavioral_decisions=sum(r['behavioral_decisions'] for r in runs),
                excluded_zero_decisions=sum(r['excluded_zero_decisions'] for r in runs),
                converged_evaluations=sum(r['converged'] for r in runs),
                mean_recorded_rounds=float(np.mean([r['recorded_rounds'] for r in runs])))


def aggregate(seed_rows):
    return dict(n_training_seeds=len(seed_rows),n_evaluations=sum(r['n_evaluations'] for r in seed_rows),
                macro={k:moments([r['macro'][k] for r in seed_rows]) for k in ['poa','gpop']},
                alpha=moments([r['alpha'] for r in seed_rows]),
                alpha_identified_evaluations=sum(r['alpha_identified_evaluations'] for r in seed_rows),
                alpha_unidentified_evaluations=sum(r['alpha_unidentified_evaluations'] for r in seed_rows),
                alpha_boundary_evaluations=sum(r['alpha_boundary_evaluations'] for r in seed_rows),
                nuisance_boundary_evaluations=sum(r['nuisance_boundary_evaluations'] for r in seed_rows),
                categories={g:{field:moments([r['categories'][g][field] for r in seed_rows])
                               for field in ['conditional_rate','uniform_baseline_mean','excess_rate']} for g in GROUPS},
                opportunities={g:sum(r['opportunities'][g] for r in seed_rows) for g in GROUPS},
                decisions=sum(r['decisions'] for r in seed_rows),behavioral_decisions=sum(r['behavioral_decisions'] for r in seed_rows),
                excluded_zero_decisions=sum(r['excluded_zero_decisions'] for r in seed_rows),
                converged_evaluations=sum(r['converged_evaluations'] for r in seed_rows),seed_rows=seed_rows)


def format_moment(x,factor=1,digits=4):
    if x['mean'] is None:return 'NA'
    mean=f"{factor*x['mean']:.{digits}f}"
    return mean+(f" ± {factor*x['sd']:.{digits}f}" if x['sd'] is not None else '')


def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def figures(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for r in result['training']:
        h=r['history'];seed=r['training_seed']
        axes[0].plot([x['episodes'] for x in h],[x['validation_mean_private_reward'] for x in h],marker='.',label=str(seed))
        axes[1].plot([x['episodes'] for x in h],[x['validation_final_poa'] for x in h],marker='.',label=str(seed))
    for name,control in result.get('validation_controls',{}).items():
        axes[0].axhline(control['mean_private_reward'],ls='--',lw=1,color='#777777' if name=='random' else '#ad702a',label=name)
        axes[1].axhline(control['final_poa'],ls='--',lw=1,color='#777777' if name=='random' else '#ad702a',label=name)
    for ax in axes:ax.set_xlabel('Training episodes');ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean private utility at decisions');axes[0].set_title('Held-out validation: checkpoint selection')
    axes[1].set_ylabel('Final welfare / 225');axes[1].set_title('Validation PoA (separate from selection score)')
    axes[1].legend(title='Training seeds / controls',ncol=3,fontsize=8)
    fig.savefig(HERE/'learning_curves.png');fig.savefig(HERE/'learning_curves.svg');plt.close(fig)
    s=result['suites']['matched_greedy'];names=list(GROUPS)
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    values=[s['categories'][g]['excess_rate']['mean']*100 for g in names]
    sd=[s['categories'][g]['excess_rate']['sd']*100 for g in names]
    ax.bar(np.arange(6),values,yerr=sd,capsize=4,color=['#468d78']*3+['#b46e56']*3,alpha=.8)
    for offset,r in zip(np.linspace(-.18,.18,len(s['seed_rows'])),s['seed_rows']):
        ax.scatter(np.arange(6)+offset,[r['categories'][g]['excess_rate']*100 for g in names],c='black',s=18,zorder=3)
    ax.axhline(0,c='black',lw=.7);ax.set_xticks(np.arange(6));ax.set_xticklabels(['Altruistic','Win-win','Pro-social\nunion','Egoistic','Lose-lose','Anti-social\nunion'])
    ax.set_ylabel('Excess conditional choice (percentage points)')
    ax.set_title(f"Fresh sequential MARL: means ± SD across {s['n_training_seeds']} training seeds")
    fig.savefig(HERE/'excess_choice_benchmark.png');fig.savefig(HERE/'excess_choice_benchmark.svg');plt.close(fig)


def report(result):
    primary=result['suites']['matched_greedy']
    n_seeds=primary['n_training_seeds']
    names={'altruistic':'Altruistic sacrifice','win_win':'Win-win','pro_social':'Pro-social union',
           'egoistic':'Egoistic gain','lose_lose':'Lose-lose','anti_social':'Anti-social union'}
    sections=[]
    sections.append(f'<h1>Fresh sequential MARL benchmark</h1><p>{n_seeds} independently trained, payoff-informed, parameter-sharing Double-DQN policies, with private utility rewards. No message board. This is a new structured benchmark, not a reproduction of the unverified historical vanilla-DQN row.</p>')
    sections.append(table(['Primary evaluation','Result'],[
        ['Training seeds / matched evaluations',f"{n_seeds} / {primary['n_evaluations']}"],
        ['PoA',format_moment(primary['macro']['poa'])],['Gpop',format_moment(primary['macro']['gpop'])],
        ['First-round fitted α',format_moment(primary['alpha'])],
        ['Identified / boundary α fits',f"{primary['alpha_identified_evaluations']} / {primary['alpha_boundary_evaluations']} of {primary['n_evaluations']}"],
        ['Converged by round 10',f"{primary['converged_evaluations']} / {primary['n_evaluations']}"],
        ['Retained / raw decisions',f"{primary['behavioral_decisions']:,} / {primary['decisions']:,}"],
        ['Zero-change decisions excluded',f"{primary['excluded_zero_decisions']:,}"]]))
    sections.append(f'<p>Uncertainty above is sample SD across {n_seeds} training-seed means. Each seed mean equally averages its 11 evaluation cases. Evaluation repetitions are not additional trained models. The archived cases share one initial population and one resident map; order seeds vary. Generalization to new cities is reported separately.</p>')
    sections.append('<h2>Choice statistics</h2>'+table(['Category','Opportunity count','Conditional choice (%)','Uniform reference (%)','Excess choice (pp)'],[
        [names[g],primary['opportunities'][g],*[format_moment(primary['categories'][g][f],100,2) for f in ['conditional_rate','uniform_baseline_mean','excess_rate']]] for g in GROUPS]))
    sections.append('<p>Opportunities count retained decisions with at least one feasible option in the category. Union columns have their own denominators and are not sums. Moves with either utility change within 1e-9 of zero are excluded, including decisions selecting them; stay remains. α uses the full original first-round menu, including zero changes and stay, with free β and a stay intercept γ. It is a descriptive fit to a learned long-term policy, not proof of an intrinsic social preference. Unidentified fits are not replaced with zero; α averages identified episode fits and its coverage is reported.</p>')
    sections.append('<h2>Individual training seeds</h2>'+table(['Seed','Selected episode','PoA','Gpop','α','Identified fits','Converged'],[
        [r['training_seed'],next(t['best_episode'] for t in result['training'] if t['training_seed']==r['training_seed']),f"{r['macro']['poa']:.4f}",f"{r['macro']['gpop']:.4f}",
         f"{r['alpha']:.4f}" if r['alpha'] is not None else 'NA',r['alpha_identified_evaluations'],r['converged_evaluations']] for r in primary['seed_rows']]))
    sections.append('<h2>Policy and initialization sensitivity</h2>'+table(['Evaluation','Cases','PoA','Gpop','α','Identified fits'],[
        [label,s['n_evaluations'],format_moment(s['macro']['poa']),format_moment(s['macro']['gpop']),format_moment(s['alpha']),s['alpha_identified_evaluations']]
        for label,s in result['suites'].items()]))
    sections.append('<p>Greedy is the prespecified primary policy. Softmax temperature 1 is a sensitivity analysis of the same selected networks. Ten newly generated cities test generalization. These evaluations were not used for checkpoint selection.</p>')
    sections.append('<h2>Controls on the same archived cases</h2>'+table(['Control','PoA mean','Gpop mean','Mean private reward','Converged'],[
        [name,f"{r['macro']['poa']:.4f}",f"{r['macro']['gpop']:.4f}",f"{r['mean_private_reward']:.4f}",f"{r['converged_evaluations']}/{r['n_evaluations']}"] for name,r in result['controls'].items()]))
    sections.append('<p>The random control samples all legal destinations and stay, including zero-change options; the analysis then applies its usual filtering. The myopic control maximizes immediate private utility and prefers stay on ties. Neither is a trained MARL policy.</p>')
    sections.append(table(['Category','Random conditional (%)','Random excess (pp)','Myopic conditional (%)','Myopic excess (pp)'],[
        [names[g],*[f"{result['controls'][name]['categories'][g][field]*100:.2f}"
                     if result['controls'][name]['categories'][g][field] is not None else 'NA'
                     for name in ['random','myopic'] for field in ['conditional_rate','excess_rate']]] for g in GROUPS]))
    sections.append('<h2>Learning curves</h2><img src="learning_curves.png" alt="Validation learning curves"><img src="excess_choice_benchmark.png" alt="Excess-choice statistics">')
    sections.append(table(['Training seed','Initial validation reward','Selected checkpoint reward','Last checkpoint reward','Selected episode'],[
        [r['training_seed'],f"{r['history'][0]['validation_mean_private_reward']:.4f}",
         f"{next(x['validation_mean_private_reward'] for x in r['history'] if x['episodes']==r['best_episode']):.4f}",
         f"{r['history'][-1]['validation_mean_private_reward']:.4f}",r['best_episode']] for r in result['training']]))
    sections.append('<p>The training budget is fixed; no formal convergence-of-learning criterion was imposed. Curves and selected-versus-last scores expose residual learning progress or instability. Control lines compare whole societies using different policies, rather than measuring unilateral best-response regret.</p>')
    sections.append('<h2>Protocol and limits</h2><ul><li>225 residents, nine blocks, capacity 50. Utility is 2ρ below or at 0.5, otherwise 1.5−ρ. Each resident takes one sequential turn per round. Full destination blocks are unavailable; stay is always available.</li><li>Each policy trains for 4,096 ten-round episodes, using the same architecture and hyperparameters. The reward is only the acting resident’s post-decision utility. Bellman transitions link that resident to its next turn, after intervening actions. Parameters and replay are shared among homogeneous agents.</li><li>The network scores each action with shared weights and exact payoff features. Q is known immediate private utility plus learned, bounded discounted continuation. On the final turn it exactly maximizes immediate private utility. This structural prior uses payoff information also provided to LLMs, and makes this a payoff-informed MARL benchmark rather than vanilla DQN.</li><li>Selection uses mean private reward on 16 separate validation cities. Initial untrained networks are diagnostics and cannot be selected. No test-based checkpoint selection. Greedy ties use the lowest-index maximizing action.</li><li>Evaluation stops after three successive rounds with at least 90% stay, or ten rounds. Macro metrics use the first round in the verified convergence window; otherwise the final round. The final state is also saved. Historical LLM logs have varying shorter horizons, so horizon limits are not perfectly matched.</li><li>Economic rules, explicit immediate payoff information and metric definitions match the LLM analysis. The DQN omits language, personal history and message-board interaction; representation is different.</li><li>These independent training seeds support a descriptive benchmark, not a broad algorithm ranking. Boundary α estimates and any failure to reach a learning plateau require caution.</li><li>Development versions and weak preliminary runs are retained under development_v1 through development_v3. Adjustments used development/validation performance; the architecture and training protocol were fixed before the initial five-seed benchmark tests. The user subsequently requested five additional seeds under the same settings; no tuning used the additional test results.</li></ul>')
    if 'seed_extension' in result['protocol']:
        sections.append('<p>Seed extension: the original five-run report, trajectories and checkpoints are preserved in <a href="archives/five_seed_42_46/report.html">the five-seed archive</a>. Seeds 47–51 add five independent training runs to seeds 42–46. Existing training checkpoints are reused; evaluations are regenerated with the extended protocol fingerprint.</p>')
    sections.append('<h2>Files and verification</h2><p><a href="benchmark_results.json">Full results and per-seed summaries</a> · <a href="protocol.json">Fixed protocol</a> · <a href="test_initial_states.json">Initial states</a> · <a href="verification.json">Replay audit</a> · <a href="example_decision.json">One complete raw decision</a></p>')
    sections.append('<p>Reproduction (Python 3.12): install <a href="requirements.txt">requirements.txt</a>, run <code>python test_benchmark.py</code>, then <code>python run_benchmark.py --workers 2</code> from this folder. Existing completed training is reused only when its configuration and model/training source fingerprints agree. The evaluation and report are regenerated.</p>')
    sections.append(f"<p>Every evaluated decision was replayed from its compressed raw trajectory: {result['verification']['audited_decisions']:,} decisions. Source hashes, checkpoint hashes, action probabilities, full candidate menus, chosen outcomes, excluded decisions and fitting diagnostics are preserved. Training histories and checkpoints are under results/seed{min(result['protocol']['training_seeds'])} through results/seed{max(result['protocol']['training_seeds'])}.</p>")
    document='<!doctype html><html lang="en"><meta charset="utf-8"><title>Fresh MARL benchmark</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#172a34}h1,h2{line-height:1.2}h2{margin-top:36px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:right;border-bottom:1px solid #dce2e5}th:first-child,td:first-child{text-align:left}thead{background:#edf2f4}.table-wrap{overflow:auto}img{width:100%;height:auto;margin:18px 0}a{color:#075f91}li{margin:8px 0}</style><body>'+''.join(sections)+'</body></html>'
    (HERE/'report.html').write_text(document,encoding='utf-8')


def main():
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert len(protocol['training_seeds'])==len(set(protocol['training_seeds']))>1
    states=json.loads((HERE/'test_initial_states.json').read_text())
    cases={c['seed']:c for c in states['cases']+states['generalization_cases']}
    datasets=[];training=[];audited=0
    for seed in protocol['training_seeds']:
        folder=HERE/'results'/f'seed{seed}'
        complete=json.loads((folder/'complete.json').read_text())
        config=json.loads((folder/'configuration.json').read_text())
        assert config['training_seed']==seed and config['protocol']==protocol['training']
        for name in ['core.py','train.py']:
            assert config['source_sha256'][name]==sha(HERE/name)
        assert complete['episodes']==protocol['training']['episodes']
        assert complete['best_checkpoint_sha256']==sha(folder/'best.pt')
        d=json.loads((folder/'evaluation_results.json').read_text())
        assert d['checkpoint_sha256']==complete['best_checkpoint_sha256']
        assert d['protocol_sha256']==sha(HERE/'protocol.json')
        assert d['test_states_sha256']==sha(HERE/'test_initial_states.json')
        for path,digest in d['source_sha256'].items():assert sha(ROOT/path)==digest
        for r in d['runs']:audited+=audit_run(r,cases)
        datasets.extend(d['runs'])
        training.append(dict(**complete,history=json.loads((folder/'training_history.json').read_text())))
        print(f'Audited seed {seed}: {len(d["runs"])} evaluations',flush=True)
    controls=json.loads((HERE/'results/controls/evaluation_results.json').read_text())
    assert len({r['best_checkpoint_sha256'] for r in training})==len(protocol['training_seeds'])
    assert controls['protocol_sha256']==sha(HERE/'protocol.json')
    assert controls['test_states_sha256']==sha(HERE/'test_initial_states.json')
    for path,digest in controls['source_sha256'].items():assert sha(ROOT/path)==digest
    for r in controls['runs']:audited+=audit_run(r,cases)
    suites={}
    for suite in ['matched_greedy','matched_softmax','generalization_greedy']:
        rows=[seed_summary(seed,[r for r in datasets if r['training_seed']==seed and r['suite']==suite]) for seed in protocol['training_seeds']]
        assert all(r['n_evaluations']==(10 if suite=='generalization_greedy' else 11) for r in rows)
        suites[suite]=aggregate(rows)
    control_results={name:seed_summary(None,[r for r in controls['runs'] if r['suite']==name]) for name in ['random','myopic']}
    verification=dict(status='passed',audited_decisions=audited,trained_policies=len(training),
                      trained_evaluations=len(datasets),control_evaluations=len(controls['runs']),
                      checks=['All raw SHA256 hashes','Complete legal menus','Every population transition',
                              'Intended equals actual moves; no reassignment','Utility deltas for every option',
                              'Existing LLM strict-zero classifier and opportunity counts','Macro outcome reconstruction',
                              'First-round alpha decision count and optimizer status','Checkpoint/protocol/initial-state provenance'])
    verification['alpha_boundary_roundoff']=[dict(training_seed=r['training_seed'],suite=r['suite'],
        evaluation_seed=r['evaluation_seed'],raw_alpha=r['alpha_fit']['alpha'],
        summary_alpha=min(1.,max(0.,r['alpha_fit']['alpha'])))
        for r in [*datasets,*controls['runs']] if r['alpha_fit']['alpha'] is not None and not 0<=r['alpha_fit']['alpha']<=1]
    verification['alpha_boundary_tolerance']=1e-9
    if 'seed_extension' in protocol:
        extension=protocol['seed_extension']
        archive=HERE/extension['original_archive']
        original=json.loads((archive/'benchmark_results.json').read_text())
        assert sha(archive/'protocol.json')==extension['original_protocol_sha256']
        old_protocol=json.loads((archive/'protocol.json').read_text())
        extended=json.loads(json.dumps(protocol))
        extended.pop('seed_extension')
        extended['training_seeds']=old_protocol['training_seeds']
        extended['evaluation']['statistics']=old_protocol['evaluation']['statistics']
        assert extended==old_protocol
        assert protocol['training_seeds']==extension['original_training_seeds']+extension['additional_training_seeds']
        for name in ['core.py','train.py','evaluate.py']:
            assert sha(HERE/name)==sha(archive/name)
        for seed in extension['original_training_seeds']:
            folder=Path('results')/f'seed{seed}'
            for name in ['best.pt','final.pt','initial.pt','latest.pt','training_history.json','complete.json','configuration.json']:
                assert sha(HERE/folder/name)==sha(archive/folder/name)
            for suite in suites:
                current=next(r for r in suites[suite]['seed_rows'] if r['training_seed']==seed)
                prior=next(r for r in original['suites'][suite]['seed_rows'] if r['training_seed']==seed)
                assert current==prior, f'Original seed {seed} changed in {suite}'
        verification['seed_extension']=dict(
            original_training_seeds=extension['original_training_seeds'],
            additional_training_seeds=extension['additional_training_seeds'],
            unchanged_training_and_evaluation_settings=True,
            original_training_artifacts_unchanged=True,
            original_seed_statistics_reproduced_exactly=True,
            original_protocol_sha256=extension['original_protocol_sha256'])
    result=dict(schema_version=1,protocol=protocol,protocol_sha256=sha(HERE/'protocol.json'),
                training=training,suites=suites,controls=control_results,verification=verification,
                evaluations=datasets,control_evaluations=controls['runs'],
                analysis_source_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
    val_control_path=HERE/'validation_controls.json'
    if val_control_path.exists():result['validation_controls']=json.loads(val_control_path.read_text())
    with gzip.open(HERE/datasets[0]['raw_trajectory'],'rt') as stream:
        dump(HERE/'example_decision.json',json.loads(stream.readline()))
    dump(HERE/'verification.json',verification)
    dump(HERE/'benchmark_results.json',result)
    figures(result);report(result)
    print(json.dumps({k:v for k,v in suites['matched_greedy'].items() if k!='seed_rows'},indent=2),flush=True)


if __name__=='__main__':main()
