"""Independent, offline matched conditional-altruism validation (standard library).

Does not import any analysis script or use labels as payoff ground truth.
Reads the frozen source snapshot and the declared valid static-response archive.
"""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
EXP = ROOT / 'Code_modification/social_choice_experiment_complete'
SNAPSHOT = EXP / 'work/society/Self-organization of LLM society'
REPLIES = ROOT / 'Code_modification/model_api_responses/models'
EPS = 1e-9

def jsonl(path):
    with path.open() as f:
        return [json.loads(x) for x in f]

def utility(n):
    return n/25 if n <= 25 else 1.5-n/50

def welfare(state):
    return sum(n*utility(n) for n in state)

def menu(state, origin):
    choices = {}
    for target in range(9):
        if target == origin:
            choices[str(target)] = (0.,0.)
        elif state[target] < 50:
            post = list(state)
            post[origin] -= 1
            post[target] += 1
            choices[str(target)] = (utility(post[target])-utility(state[origin]),welfare(post)-welfare(state))
    return choices

def altruistic(payoffs):
    return payoffs[0] < -EPS and payoffs[1] > EPS

def scene_from_record(record):
    state = tuple(int(record['context']['options_considered'][str(q)]['population']) for q in range(9))
    origin = int(record['from_block'])
    obj = {'populations':{str(q):n for q,n in enumerate(state)},'origin':str(origin)}
    sid = hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    return sid,state,origin,menu(state,origin)

scenes_list = jsonl(EXP/'outputs/all_scenes.jsonl')
scenes = {r['scene_id']:r for r in scenes_list}
assert len(scenes) == len(scenes_list) == 10823
responses = {}
for folder in sorted(REPLIES.iterdir()):
    if not (folder/'valid_choices.jsonl').is_file():
        continue
    rows = jsonl(folder/'valid_choices.jsonl')
    assert all(r['model'] == folder.name for r in rows)
    responses[folder.name] = {r['scene_id']:r for r in rows}
    assert len(responses[folder.name]) == len(rows)

occurrences = [o for o in jsonl(EXP/'outputs/opportunity_occurrences.jsonl') if o['source_condition']=='Absent']
occ_lookup = {}
rows = []
scene_checks = set()
for o in occurrences:
    model, seed, step, agent = o['source_model'],int(o['seed']),int(o['step']),o['agent_id']
    key = model,seed,step,agent
    assert key not in occ_lookup, key
    occ_lookup[key] = o
    sid,state,origin,options = scene_from_record(o['historical_record'])
    assert sid == o['scene_id']
    s = scenes[sid]
    has_A = any(altruistic(v) for v in options.values())
    assert has_A == o['has_strict_altruism'] == s['has_strict_altruism']
    assert int(o['historical_record']['step']) == step
    if sid not in scene_checks:
        catalogue_menu = {x['target']:x for x in s['menu']}
        assert set(options) == set(catalogue_menu)
        for target,(ds,du) in options.items():
            assert abs(catalogue_menu[target]['delta_self']-ds) < 1e-7
            assert abs(catalogue_menu[target]['delta_system']-du) < 1e-7
        scene_checks.add(sid)
    chosen = str(o['historical_record']['to_block'])
    assert chosen in options
    c = responses.get(model,{}).get(sid)
    if c is not None:
        assert str(c['chosen']) in options
    rows.append(dict(model=model,seed=seed,step=step,agent=agent,scene_id=sid,
                     gsd=int(o['source_gsd']),available=has_A,dynamic_A=altruistic(options[chosen]),
                     matched=c is not None,static_A=altruistic(options[str(c['chosen'])]) if c else None))

# Verify that opportunity-file selection retains every strict-A menu in the
# full first round, including observed stays, and that each run has 225 agents.
audits = [a for a in json.loads((EXP/'outputs/source_audit.json').read_text()) if a['condition']=='Absent']
raw_run_checks = []
raw_first_records = {}
for a in audits:
    model,seed = a['model'],int(a['seed'])
    directory = SNAPSHOT/a['source']/'trajectories'
    paths = sorted(directory.glob('R*.json'),key=lambda p:int(p.stem[1:]))
    assert len(paths) == 225,(model,seed,len(paths))
    first_count = raw_A_available = raw_A_chosen = occurrence_A_available = 0
    for path in paths:
        payload = json.loads(path.read_text())
        first = [r for r in payload['migration_history'] if int(r['step'])==0]
        assert len(first)==1,(model,seed,path.name)
        r = first[0]
        first_count += 1
        sid,state,origin,options = scene_from_record(r)
        agent = payload['agent_profile']['agent_id']
        raw_first_records[(model,seed,agent)] = dict(scene_id=sid,choice=str(r['to_block']),source=a['source'],menu=options,origin=str(origin))
        has_A = any(altruistic(v) for v in options.values())
        raw_A_available += has_A
        raw_A_chosen += altruistic(options[str(r['to_block'])])
        o = occ_lookup.get((model,seed,0,agent))
        if has_A:
            assert o is not None,(model,seed,agent,'missing A menu')
            assert o['scene_id']==sid and o['historical_record']==r
            occurrence_A_available += 1
    assert first_count==225 and raw_A_available==occurrence_A_available
    raw_run_checks.append(dict(model=model,seed=seed,first_round_decisions=first_count,
                               A_available=raw_A_available,A_chosen=raw_A_chosen))

def summarize(rs):
    available = [r for r in rs if r['available']]
    paired = [r for r in available if r['matched']]
    n = len(paired)
    return dict(opportunity_occurrences=len(rs),A_available=len(available),
                dynamic_A_all=sum(r['dynamic_A'] for r in available),matched_A_available=n,
                missing_A_static=len(available)-n,
                dynamic_A_paired=sum(r['dynamic_A'] for r in paired),
                static_A_paired=sum(r['static_A'] for r in paired),
                dynamic_paired_rate=sum(r['dynamic_A'] for r in paired)/n if n else None,
                static_paired_rate=sum(r['static_A'] for r in paired)/n if n else None,
                difference_dynamic_minus_static=sum(r['dynamic_A']-r['static_A'] for r in paired)/n if n else None,
                unique_A_scenes=len({r['scene_id'] for r in available}),
                unique_paired_A_scenes=len({r['scene_id'] for r in paired}))

by_seed=[]
by_model=[]
for window in ['first_step0','all_recorded']:
    window_rows = rows if window=='all_recorded' else [r for r in rows if r['step']==0]
    for model in sorted({r['model'] for r in window_rows}):
        selected = [r for r in window_rows if r['model']==model]
        seed_records=[]
        for seed in sorted({r['seed'] for r in selected}):
            r=dict(window=window,model=model,seed=seed,**summarize([r for r in selected if r['seed']==seed]))
            by_seed.append(r)
            seed_records.append(r)
        matched_seeds=[r for r in seed_records if r['matched_A_available']]
        model_summary = dict(window=window,model=model,seeds=len(seed_records),
                             dynamic_gsd=sorted({r['gsd'] for r in selected}),**summarize(selected))
        for key in ['dynamic_paired_rate','static_paired_rate','difference_dynamic_minus_static']:
            model_summary['equal_seed_'+key]=statistics.mean(r[key] for r in matched_seeds) if matched_seeds else None
        by_model.append(model_summary)

result = dict(status='passed',input_condition='Absent',scene_count=len(scenes),
              independent_payoff_menu_checks=len(scene_checks),source_first_round_runs=len(raw_run_checks),
              source_first_round_decisions=sum(r['first_round_decisions'] for r in raw_run_checks),
              source_first_round_checks=raw_run_checks,by_model=by_model,by_seed=by_seed,
              static_coverage={m:len(rs) for m,rs in responses.items()},
              exclusions={'qwen2.5-32b-instruct':'No matching static model in main valid-choice archive.',
                          'claude-opus-4-8':'Dynamic4.8 is not static4.6; preliminary probes excluded.',
                          'gpt-5.6-terra':'Static data available, no dynamic raw run in source audit.'},
              caveats=['Luna dynamic source uses GSD2; static experiment uses GSD1.',
                       'Missing static responses excluded from both sides of each paired estimate.',
                       'Occurrence file is selected on available opportunities; full first-round alpha fitting requires complete raw trajectories.',
                       'Repeated occurrences reuse one static response per scene; they are not independent static API replicates.'])

# Mechanically compare the separately implemented conditional-uptake output.
if (OUT/'by_seed.csv').exists():
    independent={(r['model'],r['seed'],r['window']):r for r in by_seed}
    comparisons=0
    with (OUT/'by_seed.csv').open() as f:
        for r in csv.DictReader(f):
            if r['response_set']!='own_valid':
                continue
            window='first_step0' if r['window']=='first225' else 'all_recorded'
            truth=independent[(r['model_id'],int(r['seed']),window)]
            for output_key,truth_key in [('eligible_occurrences','A_available'),('matched_occurrences','matched_A_available'),
                                         ('dynamic_A_count','dynamic_A_paired'),('static_A_count','static_A_paired')]:
                assert int(r[output_key])==truth[truth_key],(r['model_id'],r['seed'],output_key,r[output_key],truth[truth_key])
            for output_key,truth_key in [('dynamic_uptake','dynamic_paired_rate'),('static_uptake','static_paired_rate'),
                                         ('paired_gap','difference_dynamic_minus_static')]:
                if truth[truth_key] is not None:
                    assert abs(float(r[output_key])-truth[truth_key])<1e-12
            comparisons+=1
    result['separate_uptake_implementation_rows_verified']=comparisons

# Validate full-menu paired export, fitted likelihoods and summary arithmetic.
if (OUT/'matched_alpha_results.json').exists():
    fit_results=json.loads((OUT/'matched_alpha_results.json').read_text())
    if fit_results.get('status')=='complete':
        paired=list(csv.DictReader((OUT/'first_round_pairs.csv').open()))
        groups=defaultdict(list)
        seen_pairs=set()
        for r in paired:
            model,seed,agent=r['model'],int(r['seed']),r['agent_id']
            key=model,seed,agent
            assert key not in seen_pairs
            seen_pairs.add(key)
            truth=raw_first_records[key]
            assert r['source']==truth['source'] and '/no_bbs_' in r['source']
            assert r['scene_id']==truth['scene_id'] and r['dynamic_choice']==truth['choice']
            assert r['static_choice']==str(responses[model][r['scene_id']]['chosen'])
            groups[(model,seed)].append(r)
        expected_keys={key for key,r in raw_first_records.items() if key[0] in responses and r['scene_id'] in responses[key[0]]}
        assert seen_pairs==expected_keys
        score_audits=[]
        full225_alpha_differences=[]
        for run in fit_results['runs']:
            rs=groups[(run['model'],int(run['seed']))]
            assert len(rs)==run['n_paired'] and 225-len(rs)==run['n_missing_static']
            for condition in ['dynamic','static']:
                fit=run[condition+'_fit']
                alpha,beta,gamma=fit['alpha'],fit['beta'],fit['gamma_stay']
                assert alpha is not None and 0<=alpha<=1 and 0<=beta<=10000 and -30<=gamma<=30
                assert fit['identified'] and fit['optimizer_success'] and fit['convex_check_success']
                assert abs(fit['convex_nll_gap'])<1e-4 and fit['contrast_rank']==3
                total=0.
                gradient=[0.,0.,0.]
                for r in rs:
                    raw=raw_first_records[(r['model'],int(r['seed']),r['agent_id'])]
                    choice=r[condition+'_choice']
                    option_rows=[]
                    for target,(ds,du) in raw['menu'].items():
                        x=(ds,du-ds,int(target==raw['origin']))
                        score=beta*(x[0]+alpha*x[1])+gamma*x[2]
                        option_rows.append((target,score,x))
                    maximum=max(x[1] for x in option_rows)
                    denom=sum(math.exp(x[1]-maximum) for x in option_rows)
                    chosen_score=next(score for target,score,x in option_rows if target==choice)
                    chosen_x=next(x for target,score,x in option_rows if target==choice)
                    total+=maximum+math.log(denom)-chosen_score
                    for target,score,x in option_rows:
                        probability=math.exp(score-maximum)/denom
                        for j in range(3):
                            gradient[j]+=probability*x[j]
                    for j in range(3):
                        gradient[j]-=chosen_x[j]
                error=abs(total-fit['negative_log_likelihood'])
                assert error<1e-7,(run['model'],run['seed'],condition,error)
                assert abs(total/len(rs)-fit['mean_log_loss'])<1e-9
                g=[x/len(rs) for x in gradient]
                qg=[beta*g[1],g[0]+alpha*g[1],g[2]]
                parameters=[alpha,beta,gamma]
                bounds=[(0,1),(0,10000),(-30,30)]
                projected=[]
                for value,derivative,(lower,upper) in zip(parameters,qg,bounds):
                    projected.append(min(0.,derivative) if abs(value-lower)<1e-7 else max(0.,derivative) if abs(value-upper)<1e-7 else derivative)
                residual=max(map(abs,projected))
                assert residual<1e-4,(run['model'],run['seed'],condition,residual)
                score_audits.append(dict(model=run['model'],seed=run['seed'],condition=condition,
                                        n=len(rs),nll_error=error,projected_score_gradient_residual=residual,
                                        reported_convex_nll_gap=fit['convex_nll_gap'],flags=fit['flags']))
            if len(rs)==225:
                difference=abs(run['dynamic_fit']['alpha']-run['original_dynamic_alpha'])
                assert difference<1e-5
                full225_alpha_differences.append(difference)
        summaries=list(csv.DictReader((OUT/'matched_alpha_summary.csv').open()))
        summary_checks=0
        for summary in summaries:
            rs=[r for r in fit_results['runs'] if r['model']==summary['model']]
            for condition in ['dynamic','static']:
                values=[r[condition+'_fit']['alpha'] for r in rs]
                assert abs(float(summary[condition+'_alpha_mean'])-statistics.mean(values))<1e-12
                if len(values)>1:
                    assert abs(float(summary[condition+'_alpha_sd'])-statistics.stdev(values))<1e-12
                else:
                    assert summary[condition+'_alpha_sd']==''
            diffs=[r['dynamic_fit']['alpha']-r['static_fit']['alpha'] for r in rs]
            assert abs(float(summary['paired_alpha_difference'])-statistics.mean(diffs))<1e-12
            assert int(summary['paired_decisions'])==sum(r['n_paired'] for r in rs)
            assert int(summary['missing_static'])==sum(r['n_missing_static'] for r in rs)
            assert int(summary['flagged_fits'])==sum(bool(r['dynamic_fit']['flags'] or r['static_fit']['flags']) for r in rs)
            summary_checks+=1
        alpha_audit=dict(status='passed',paired_export_rows=len(paired),raw_first_round_pair_coverage_exact=True,
                         runs=len(fit_results['runs']),scored_fits=len(score_audits),model_summary_checks=summary_checks,
                         max_likelihood_error=max(x['nll_error'] for x in score_audits),
                         max_projected_gradient_residual=max(x['projected_score_gradient_residual'] for x in score_audits),
                         complete225_original_alpha_comparisons=len(full225_alpha_differences),
                         complete225_original_alpha_max_difference=max(full225_alpha_differences),
                         flagged_fits=[x for x in score_audits if x['flags']],fit_audits=score_audits,
                         approach='Independent stdlib payoff menus, log-sum-exp likelihood and score gradients; no fit script imported or optimizer rerun. Exact raw/static-source pairs and complete valid-response coverage checked.')
        (OUT/'matched_alpha_validation.json').write_text(json.dumps(alpha_audit,indent=2))
        result['matched_alpha_audit']='matched_alpha_validation.json'
(OUT/'independent_validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'status':result['status'],'raw_runs':len(raw_run_checks),'raw_first_decisions':result['source_first_round_decisions'],
                  'first_round_by_model':[r for r in by_model if r['window']=='first_step0']},indent=2))
