"""Log every feasible alternative, intended action, state and utility; fit alpha."""
import argparse
from collections import Counter
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from core import (N,Q,H,U,HERE,ROOT,QNetwork,candidates,choose,dump,macro,move,
                  observe,orders,qvalues,sha)
sys.path.insert(0, str(ROOT/'Code_modification/social_choice_export'))
sys.path.insert(0, str(ROOT/'Code_modification/alpha_calculation_code/outputs'))
from conditional_probability import GROUPS, STRICT_CATEGORIES, ZERO_POLICY, classify
from alpha_estimates import SPECIFICATION
from fit_fixed_beta import compare_fits


def evaluate_case(net, case, training_seed, mode, suite, folder, max_rounds=10):
    loc=np.array([case['locations']],dtype=np.int64)
    pop=np.array([np.bincount(loc[0],minlength=Q)])
    initial=macro(pop[0])
    rng=np.random.default_rng(9000000+case['seed'])
    stats={g:dict(opportunities=0,selected=0,uniform_baseline_sum=0.) for g in GROUPS}
    chosen_counts=Counter();excluded=Counter();first=[];round_history=[];stays=[]
    decision_count=0;convergence_step=None;reward_sum=0.
    folder.mkdir(exist_ok=True,parents=True)
    raw_path=folder/f"case{case['seed']}.jsonl.gz"
    with gzip.open(raw_path,'wt',encoding='utf-8',compresslevel=5) as stream:
        for rnd in range(max_rounds):
            order=orders([case['seed']],rnd)[0]
            n_stays=0
            for turn,aid in enumerate(order):
                agent=np.array([aid]);origin=int(loc[0,aid]);before=pop[0].copy()
                x,valid=observe(pop,loc,agent,remaining=max_rounds-rnd)
                options=candidates(before,origin)
                if mode=='myopic':
                    q=np.full((1,Q),-2.,dtype=np.float64)
                    for c in options:q[0,int(c['target'])]=U[before[origin]]+c['delta_self']
                    # Prefer staying if it is an immediate-utility maximizer.
                    if q[0,origin]>=q[0].max()-1e-12:q[0,origin]+=1e-10
                    a,prob=choose(q,valid,'greedy',rng)
                elif mode=='random':
                    q=np.zeros((1,Q));a,prob=choose(q,valid,'random',rng)
                else:
                    q=qvalues(net,x);a,prob=choose(q,valid,mode,rng)
                target=int(a[0]);selected=next(c for c in options if c['target']==str(target))
                category='Stay' if target==origin else classify(selected['delta_self'],selected['delta_system'])
                move(pop,loc,agent,a)
                own_after=float(U[pop[0,target]])
                assert abs(own_after-float(U[before[origin]])-selected['delta_self'])<1e-10
                assert abs(float(pop[0]@U[pop[0]])-float(before@U[before])-selected['delta_system'])<1e-9
                e=dict(training_seed=training_seed,evaluation_seed=case['seed'],suite=suite,policy_mode=mode,
                       agent_id=case['agent_ids'][int(aid)],round=rnd,turn=turn,
                       from_block=str(origin),to_block=str(target),intended_target=str(target),
                       actual_target=str(target),forced_reassignment=False,
                       pre_population=before.tolist(),post_population=pop[0].tolist(),
                       rounds_remaining=max_rounds-rnd,
                       available_targets=[c['target'] for c in options],candidates=options,
                       q_values=q[0].tolist() if net is not None else None,
                       policy_probabilities=prob[0].tolist(),action_type=category,
                       own_utility_before=float(U[before[origin]]),own_utility_after=own_after,
                       learning_reward=own_after,penalty=0.)
                stream.write(json.dumps(e,separators=(',',':'),allow_nan=False)+'\n')
                if rnd==0:first.append(e)
                decision_count+=1;reward_sum+=own_after;chosen_counts[category]+=1
                n_stays+=int(target==origin)
                if category!='Stay' and category not in STRICT_CATEGORIES:
                    excluded[category]+=1
                    continue
                counts=Counter(classify(c['delta_self'],c['delta_system']) for c in options
                               if c['target']!=str(origin) and classify(c['delta_self'],c['delta_system']) in STRICT_CATEGORIES)
                for g,members in GROUPS.items():
                    k=sum(counts[c] for c in members)
                    if k:
                        stats[g]['opportunities']+=1
                        stats[g]['selected']+=int(category in members)
                        stats[g]['uniform_baseline_sum']+=k/(sum(counts.values())+1)
            stays.append(n_stays)
            round_history.append(dict(round=rnd,stay_count=n_stays,**macro(pop[0])))
            if len(stays)>=3 and min(stays[-3:])>=.9*N:
                convergence_step=rnd-2
                break
    for s in stats.values():
        n=s['opportunities']
        s['conditional_rate']=s['selected']/n if n else None
        s['uniform_baseline_mean']=s['uniform_baseline_sum']/n if n else None
        s['excess_rate']=s['conditional_rate']-s['uniform_baseline_mean'] if n else None
    fitted=compare_fits(first)['free_beta']
    if not fitted['optimizer_success']:
        raise RuntimeError(f'Alpha optimizer failed: {training_seed}/{suite}/{case["seed"]}')
    endpoint=convergence_step if convergence_step is not None else len(round_history)-1
    result=dict(training_seed=training_seed,evaluation_seed=case['seed'],suite=suite,policy_mode=mode,
                source_initialization=case['source'],source_initialization_sha256=case['source_sha256'],
                raw_trajectory=raw_path.relative_to(HERE).as_posix(),raw_sha256=sha(raw_path),
                decisions=decision_count,behavioral_decisions=decision_count-sum(excluded.values()),
                excluded_zero_decisions=sum(excluded.values()),excluded_categories=dict(excluded),
                chosen_categories=dict(chosen_counts),categories=stats,alpha_fit=fitted,
                initial_macro=initial,macro={k:round_history[endpoint][k] for k in ['poa','gpop','welfare','optimal_welfare','populations']},
                final_macro={k:round_history[-1][k] for k in ['poa','gpop','welfare','optimal_welfare','populations']},
                round_history=round_history,convergence_step=convergence_step,macro_evaluation_step=endpoint,
                converged=convergence_step is not None,recorded_rounds=len(round_history),
                mean_private_reward=reward_sum/decision_count,displacement_count=0,
                zero_policy=ZERO_POLICY,alpha_specification=SPECIFICATION)
    dump(folder/f"case{case['seed']}_metrics.json",result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int)
    p.add_argument('--controls',action='store_true')
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    data=json.loads((HERE/'test_initial_states.json').read_text())
    cases=data['cases'][:1] if args.pilot else data['cases']
    if args.controls:
        jobs=[('random',None,'random',cases),('myopic',None,'myopic',cases)]
        out=HERE/'results'/'controls'
        checkpoint=None
    else:
        if args.seed is None:raise ValueError('--seed required')
        out=HERE/('pilot' if args.pilot else f'results/seed{args.seed}')
        checkpoint=out/'best.pt'
        net=QNetwork();net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));net.eval()
        jobs=[('matched_greedy',net,'greedy',cases),('matched_softmax',net,'softmax',cases)]
        if not args.pilot:jobs.append(('generalization_greedy',net,'greedy',data['generalization_cases']))
    all_runs=[]
    for suite,net,mode,selected in jobs:
        for case in selected:
            result=evaluate_case(net,case,args.seed,mode,suite,out/'evaluation'/suite)
            result['checkpoint_sha256']=sha(checkpoint) if checkpoint else None
            all_runs.append(result)
        values=[r for r in all_runs if r['suite']==suite]
        print(json.dumps(dict(training_seed=args.seed,suite=suite,n_cases=len(values),
              poa_mean=float(np.mean([r['macro']['poa'] for r in values])),
              gpop_mean=float(np.mean([r['macro']['gpop'] for r in values])),
              alpha_identified=sum(r['alpha_fit']['alpha'] is not None for r in values))),flush=True)
    dump(out/'evaluation_results.json',dict(checkpoint_sha256=sha(checkpoint) if checkpoint else None,
         protocol_sha256=sha(HERE/'protocol.json'),test_states_sha256=sha(HERE/'test_initial_states.json'),
         source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [
             HERE/'core.py',HERE/'evaluate.py',
             ROOT/'Code_modification/alpha_calculation_code/outputs/fit_alpha.py',
             ROOT/'Code_modification/alpha_calculation_code/outputs/fit_fixed_beta.py']},runs=all_runs))


if __name__=='__main__':main()
