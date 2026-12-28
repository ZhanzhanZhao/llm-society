"""Attach audited first-round preference-alpha fits to the social-choice export.

Reuses matching original free-beta/free-gamma fits; fits missing runs offline.
Alpha deliberately retains the original full menu, including zero changes/stay.
"""
import hashlib
import json
import sys
from pathlib import Path

SPECIFICATION = {
    'model': 'softmax(beta * (delta_self + alpha * delta_others) + gamma * is_stay)',
    'window': 'first recorded round',
    'alpha_bounds': [0, 1],
    'beta_bounds': [0, 10000],
    'gamma_bounds': [-30, 30],
    'menu': 'All original feasible options and stay, including zero utility changes.',
    'aggregation': 'Unweighted per-run mean and sample SD; not a confidence interval.',
}


def attach_alpha(payload, root, out):
    from conditional_probability import moments

    package = root / 'Code_modification' / 'alpha_calculation_code'
    source = package / 'outputs' / 'beta1_sensitivity' / 'results.json'
    legacy = json.loads(source.read_text()) if source.exists() else {'runs': []}
    legacy_by_path = {r['source'].split('/Data/', 1)[-1]: r for r in legacy['runs']}
    cache_path = out / 'alpha_results.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache_by_source = ({r['source']: r for r in cache['runs']}
                       if cache.get('specification') == SPECIFICATION else {})
    records = []
    for run in payload['runs']:
        cached = cache_by_source.get(run['source'])
        if cached and cached['source_sha256'] == run['source_sha256']:
            record = cached
        else:
            path = root / run['source']
            digest = hashlib.sha256()
            trajectories = []
            for file in sorted((path / 'trajectories').glob('*.json')):
                raw = json.loads(file.read_text(encoding='utf-8-sig'))
                digest.update(json.dumps(raw, sort_keys=True).encode())
                trajectories.append(raw)
            if len(trajectories) != 225:
                raise ValueError(f'Incomplete trajectories for alpha: {path}')
            previous = legacy_by_path.get(run['source'].removeprefix('Data/'))
            if previous and previous['trajectory_sha256'] == digest.hexdigest():
                fitted = previous['first_round']['free_beta']
                provenance = source.relative_to(root).as_posix()
            else:
                sys.path.insert(0, str(package / 'outputs'))
                sys.path.insert(0, str(package / 'work'))
                from candidate_events import event
                from fit_fixed_beta import compare_fits
                first = min(h['step'] for t in trajectories for h in t['migration_history'])
                events = [event(h, t['agent_profile']['agent_id']) for t in trajectories
                          for h in t['migration_history'] if h['step'] == first]
                if len(events) != 225 or len({e['agent_id'] for e in events}) != 225:
                    raise ValueError(f'Incomplete first round for alpha: {path}')
                fitted = compare_fits(events)['free_beta']
                provenance = 'Offline fit using alpha_calculation_code free-beta/free-gamma estimator'
                print(f"Fitted alpha: {run['model']} / {run['condition']}: {fitted['alpha']}", flush=True)
            if not fitted['optimizer_success'] or not fitted['identified'] or fitted['alpha'] is None:
                raise ValueError(f'Unresolved alpha fit: {path}')
            if fitted['n_decisions'] != 225:
                raise ValueError(f'Unexpected alpha window: {path}')
            record = dict(source=run['source'], source_sha256=run['source_sha256'],
                          trajectory_sha256=digest.hexdigest(), model=run['model'], seed=run['seed'],
                          condition=run['condition'], gsd_level=run['gsd_level'],
                          provenance=provenance, fit=fitted)
        run['alpha_fit'] = record['fit']
        records.append(record)
    for row in payload['summary']:
        selected = [r for r in payload['runs'] if r['model']==row['model'] and r['condition']==row['condition']]
        row['alpha_pref'] = moments([r['alpha_fit']['alpha'] for r in selected])
        row['alpha_boundary_runs'] = sum(r['alpha_fit']['alpha_on_boundary'] for r in selected)
    for row in payload.get('report_only_rows', []):
        row['alpha_pref'] = moments([])
        row['alpha_boundary_runs'] = 0
    payload['alpha_specification'] = SPECIFICATION
    out.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(specification=SPECIFICATION, runs=records), indent=2), encoding='utf-8')
