"""Offline alpha fits on exactly paired first-round no-board scene occurrences.

Both static and dynamic choices use identical scenes and occurrence weights in
each seed. This is separate from the published static ten-subset summary.
"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import statistics
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'Code_modification/social_choice_experiment_complete'
OUT = HERE / 'all_models_no_board_static'
RESPONSE_ROOT = ROOT / 'Code_modification/model_api_responses'
MODELS = ['deepseek-reasoner','gemini-2.5-pro','qwen3-8b','qwen3-32b',
          'o3-mini','glm-4.7','claude-sonnet-4-6','gpt-5.6-luna']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def stats(xs):
    return dict(mean=statistics.mean(xs),sd=statistics.stdev(xs) if len(xs)>1 else None)


def main():
    OUT.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('static_fitter',EXP/'outputs/fit_pooled_alpha.py')
    fitter=importlib.util.module_from_spec(spec);spec.loader.exec_module(fitter)
    manifest=json.loads((ROOT/'Code_modification/social_choice_export/conditional_probability_results.json').read_text())
    audit_lookup={r['source']:r for r in json.loads((EXP/'outputs/source_audit.json').read_text())}
    with (EXP/'outputs/all_scenes.jsonl').open() as f:scenes={r['scene_id']:r for r in map(json.loads,f)}
    choices={}
    for model in MODELS:
        with (RESPONSE_ROOT/'models'/model/'valid_choices.jsonl').open() as f:
            choices[model]={r['scene_id']:str(r['chosen']) for r in map(json.loads,f)}
    run_results=[];all_pairs=[];audits=[]
    cache_path=OUT/'matched_alpha_results.json'
    cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache_runs={r['source']:r for r in cache.get('runs',[])}
    selected=[r for r in manifest['runs'] if r['condition']=='Absent' and r['model_key'] in MODELS]
    for index,run in enumerate(selected,1):
        model=run['model_key'];source=run['source']
        path=EXP/'work/society/Self-organization of LLM society'/source/'trajectories'
        files=sorted(path.glob('R*.json'),key=lambda p:int(p.stem[1:]));assert len(files)==225
        digest=hashlib.sha256(); first=[];steps={};full_count=0
        for file in files:
            raw=file.read_bytes();digest.update(file.name.encode());digest.update(raw)
            history=json.loads(raw)['migration_history'];full_count+=len(history)
            for rec in history:
                step=int(rec['step']);steps[step]=steps.get(step,0)+1
                if step==0:first.append((file.stem,rec))
        expected=audit_lookup[source]
        assert digest.hexdigest()==expected['trajectory_sha256'],source
        assert full_count==expected['counts']['all_decisions']==run['decisions']
        assert len(first)==225 and all(n==225 for n in steps.values())
        pairs=[];missing=[]
        for agent,rec in first:
            state=rec['context'].get('true_block_state') or rec['context']['options_considered']
            pops={str(k):int(v['population']) for k,v in state.items()}
            payload=dict(populations=pops,origin=str(rec['from_block']))
            sid=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            scene=scenes[sid];assert scene['populations']==pops and scene['origin']==str(rec['from_block'])
            dynamic=str(rec['to_block']);menu={str(a['target']):a for a in scene['menu']};assert dynamic in menu
            chosen=menu[dynamic];logged=rec['context']['scenario_analysis']
            assert abs(chosen['delta_self']-(logged['move']['individual_reward']-logged['stay']['individual_reward']))<1e-7
            assert abs(chosen['delta_system']-(logged['move']['system_total_reward']-logged['stay']['system_total_reward']))<1e-7
            static=choices[model].get(sid)
            if static is None:
                missing.append(dict(agent=agent,scene_id=sid));continue
            assert static in menu
            row=dict(model=model,seed=run['seed'],gsd_level=run['gsd_level'],agent_id=agent,scene_id=sid,
                     dynamic_choice=dynamic,static_choice=static,source=source)
            pairs.append(row);all_pairs.append(row)
        fingerprint=hashlib.sha256(json.dumps(pairs,sort_keys=True).encode()).hexdigest()
        old=cache_runs.get(source)
        if old and old.get('paired_fingerprint')==fingerprint:
            result=old
        else:
            print(f'Fitting {index}/{len(selected)}: {model} seed{run["seed"]}, {len(pairs)} pairs',flush=True)
            dynamic_fit=fitter.estimate([(scenes[r['scene_id']],r['dynamic_choice']) for r in pairs],profile=False)
            static_fit=fitter.estimate([(scenes[r['scene_id']],r['static_choice']) for r in pairs],profile=False)
            result=dict(model=model,seed=run['seed'],gsd_level=run['gsd_level'],source=source,
                n_original=225,n_paired=len(pairs),n_missing_static=len(missing),missing_static=missing,
                n_unique_scenes=len({r['scene_id'] for r in pairs}),paired_fingerprint=fingerprint,
                dynamic_fit=dynamic_fit,static_fit=static_fit,
                original_dynamic_alpha=run['alpha_fit']['alpha'],
                comparable_setting=run['gsd_level']==1)
        run_results.append(result)
        audits.append(dict(source=source,trajectory_sha256=digest.hexdigest(),digest_matches_archive=True,
                           all_round_sizes_225=True,full_record_count=full_count,first_round=225,matched=len(pairs)))
        # Checkpoint computed fits only. Partial status prevents a misleading final result.
        cache_path.write_text(json.dumps(dict(status='partial',runs=run_results),indent=2))
    rng=np.random.RandomState(20261004);summary=[];by_seed=[]
    for model in MODELS:
        rs=[r for r in run_results if r['model']==model]
        valid=[r for r in rs if r['dynamic_fit']['alpha'] is not None and r['static_fit']['alpha'] is not None]
        for r in rs:
            dy,st=r['dynamic_fit'],r['static_fit']
            by_seed.append(dict(model=model,seed=r['seed'],n_paired=r['n_paired'],n_missing_static=r['n_missing_static'],
                dynamic_alpha=dy['alpha'],static_alpha=st['alpha'],
                alpha_difference=dy['alpha']-st['alpha'] if dy['alpha'] is not None and st['alpha'] is not None else None,
                dynamic_beta=dy['beta'],static_beta=st['beta'],dynamic_gamma=dy['gamma_stay'],static_gamma=st['gamma_stay'],
                dynamic_nll=dy['mean_log_loss'],static_nll=st['mean_log_loss'],
                dynamic_flags=';'.join(dy['flags']),static_flags=';'.join(st['flags']),
                original_dynamic_alpha=r['original_dynamic_alpha'],comparable_setting=r['comparable_setting']))
        if valid:
            dy=[r['dynamic_fit']['alpha'] for r in valid];st=[r['static_fit']['alpha'] for r in valid]
            diff=np.asarray(dy)-st
            boot=rng.choice(diff,size=(20000,len(diff)),replace=True).mean(axis=1) if len(diff)>1 else None
            item=dict(model=model,seeds=len(rs),identified_paired_seeds=len(valid),paired_decisions=sum(r['n_paired'] for r in rs),
                original_decisions=225*len(rs),missing_static=sum(r['n_missing_static'] for r in rs),
                static_alpha_mean=stats(st)['mean'],static_alpha_sd=stats(st)['sd'],
                dynamic_alpha_mean=stats(dy)['mean'],dynamic_alpha_sd=stats(dy)['sd'],
                paired_alpha_difference=float(diff.mean()),
                paired_difference_ci_low=float(np.quantile(boot,.025)) if boot is not None else None,
                paired_difference_ci_high=float(np.quantile(boot,.975)) if boot is not None else None,
                flagged_fits=sum(bool(r['dynamic_fit']['flags'] or r['static_fit']['flags']) for r in rs),
                comparable_setting=all(r['comparable_setting'] for r in rs))
            summary.append(item)
    save_csv('matched_alpha_by_seed.csv',by_seed)
    save_csv('matched_alpha_summary.csv',summary)
    save_csv('first_round_pairs.csv',all_pairs)
    meta=dict(status='complete',scope='No-board first round only. Same observed scene occurrences for static and dynamic choices within each seed.',
        specification='P(a) proportional to exp(beta*(delta_self+alpha*delta_others)+gamma_stay*is_stay), alpha in[0,1]. All legal destinations, stays and zero-change moves retained.',
        static_estimand='Static choices refitted on each dynamic run\'s exact paired scene distribution, including repeated scenes. Not the shared-catalogue ten-subset estimate.',
        aggregation='Unweighted seed mean and sample SD. Difference is mean of within-seed fitted alpha differences. Both alpha fits must be identified. Raw choices pooled in the separate uptake analysis.',
        uncertainty='20000 paired-seed bootstrap draws, RNG20261004; unavailable for n=1. Conditions on the one saved static response per scene, reused across occurrences/seeds. Does not capture independent static-repeat or backend uncertainty; no causal history or multiplicity-adjusted claim.',
        nuisance='Alpha, beta and gamma_stay are jointly refitted in each condition. Alpha differences alone need not track action-rate differences.',
        gsd='Luna has GSD2 dynamic vsGSD1 static; kept as a flagged supplementary comparison.',
        validation='Raw snapshot trajectory hashes match source_audit; all225 citizens present atstep0; dynamic chosen payoffs match logs; paired sceneIDs and both choices legal.',
        audits=audits,runs=run_results,summary=summary,
        fingerprints={str(p.relative_to(ROOT)):sha(p) for p in [EXP/'outputs/all_scenes.jsonl',EXP/'outputs/source_audit.json',EXP/'outputs/fit_pooled_alpha.py']})
    cache_path.write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
