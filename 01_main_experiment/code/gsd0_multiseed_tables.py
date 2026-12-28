"""Build the expanded GSD=0 table from the uploaded variance-0.7 run bundle.

Reuse the main table's raw-count reconstruction, free-beta/free-gamma alpha
estimator and welfare recovery. No model APIs or simulations are invoked.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from alpha_estimates import SPECIFICATION
from conditional_probability import (
    GROUPS, HERE, MODELS, ZERO_POLICY, compute_run, moments, project_root,
)
from welfare_recovery import attach_welfare_recovery

MODEL_LABELS = {
    **{key: value for key, value in MODELS.items() if key != 'qwen2.5-32b-instruct'},
    'gpt-5.6-luna': 'GPT-5.6-Luna',
    'claude-opus-4-6': 'Claude-Opus-4.6',
    'gpt-5.6-sol': 'GPT-5.6-Sol',
    'gpt-5.6-terra': 'GPT-5.6-Terra',
}
CONDITIONS = {'no_bbs': 'Absent', 'with_bbs': 'Present'}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def inventory(root, data):
    historical = json.loads((data / 'historical_valid_runs.json').read_text())
    historical_keys = {(r['model'], r['condition'], r['seed']): r for r in historical}
    rows = []
    for path in sorted(data.glob('seed*/*/*_var0.7_gsd0')):
        model = path.parent.name
        seed = int(path.parent.parent.name.removeprefix('seed'))
        board = 'with_bbs' if path.name.startswith('with_bbs') else 'no_bbs'
        if model not in MODEL_LABELS or path.name != f'{board}_var0.7_gsd0':
            raise ValueError(f'Unexpected treatment/model folder: {path}')
        state = json.loads((path / 'simulation_state.json').read_text())
        trajectories = list((path / 'trajectories').glob('R*.json'))
        if len(trajectories) != 225:
            raise ValueError(f'Incomplete run: {path}')
        legacy = historical_keys.get((model, board, seed))
        if legacy:
            seed_note = ('Seed label from the historical import manifest; the original '
                         'legacy state lacks an execution-order seed.'
                         if 'random_seed' not in state else 'Seed recorded in run state.')
            provenance = dict(kind='historical_import', original_source=legacy['source'],
                              raw_api_response_available=False,
                              historical_temperature_verified=False)
        else:
            completion = data / 'completed' / f'{model}_seed{seed}_{board}.json'
            record = json.loads(completion.read_text())
            if (not record['validated'] or record['gsd_level'] != 0 or
                    record['temperature'] != 0 or state.get('gsd_level') != 0 or
                    state.get('random_seed') != seed):
                raise ValueError(f'Inconsistent completion/state metadata: {path}')
            api_file = data / 'api_responses' / f'{model}_seed{seed}_{board}.jsonl'
            if not api_file.is_file():
                raise ValueError(f'Missing archived API responses: {path}')
            seed_note = 'Seed explicitly recorded in run state and completion record.'
            provenance = dict(kind='new_validated_run', temperature=0,
                              completion_record=completion.relative_to(root).as_posix(),
                              api_response_file=api_file.relative_to(root).as_posix(),
                              recorded_decisions=record['decisions'])
        rows.append(dict(model=MODEL_LABELS[model], model_key=model, seed=seed,
                         condition=CONDITIONS[board], gsd_level=0, variance=0.7,
                         source=path.relative_to(root).as_posix(),
                         seed_verified='random_seed' in state,
                         seed_provenance=seed_note, provenance=provenance))
    counts = Counter((r['model_key'], r['condition']) for r in rows)
    if len(rows) != 66 or len(counts) != 22 or set(counts.values()) != {3}:
        raise ValueError(f'Expected 11 models with three runs per board: {counts}')
    return rows


def fit_alpha(run, root, cache, pool):
    matching = cache.get(run['source'])
    if matching and matching['source_sha256'] == run['source_sha256']:
        return matching
    trajectories = []
    digest = hashlib.sha256()
    for file in sorted((root / run['source'] / 'trajectories').glob('*.json')):
        raw = json.loads(file.read_text(encoding='utf-8-sig'))
        digest.update(json.dumps(raw, sort_keys=True).encode())
        trajectories.append(raw)
    signature = digest.hexdigest()
    previous = pool.get(signature)
    if previous:
        fitted = copy.deepcopy(previous['fit'])
        provenance = 'Existing GSD=0 first-round fit; canonical trajectory SHA-256 matched.'
    else:
        package = root / 'Code_modification' / 'alpha_calculation_code'
        sys.path.insert(0, str(package / 'outputs'))
        sys.path.insert(0, str(package / 'work'))
        from candidate_events import event
        from fit_fixed_beta import compare_fits
        first = min(h['step'] for t in trajectories for h in t['migration_history'])
        events = [event(h, t['agent_profile']['agent_id']) for t in trajectories
                  for h in t['migration_history'] if h['step'] == first]
        if len(events) != 225 or len({e['agent_id'] for e in events}) != 225:
            raise ValueError(f'Incomplete first-round alpha window: {run["source"]}')
        fitted = compare_fits(events)['free_beta']
        provenance = 'Offline main-table free-beta/free-gamma estimator; full first-round menus.'
    if not fitted['optimizer_success']:
        raise ValueError(f'Unresolved numerical fit: {run["source"]}')
    if fitted['n_decisions'] != 225 or not fitted['all_candidates_and_stays_included']:
        raise ValueError(f'Inconsistent alpha specification: {run["source"]}')
    if not fitted['identified']:
        # A rank-deficient or beta-zero fit has no estimable alpha, not alpha=0.
        fitted['alpha'] = None
    return dict(source=run['source'], source_sha256=run['source_sha256'],
                trajectory_sha256=signature, model=run['model'], model_key=run['model_key'],
                seed=run['seed'], condition=run['condition'], gsd_level=0,
                provenance=provenance, fit=fitted)


def summarize(runs):
    rows = []
    for condition in CONDITIONS.values():
        for key, label in MODEL_LABELS.items():
            selected = [r for r in runs if r['model_key'] == key and r['condition'] == condition]
            rows.append(dict(
                model=label, model_key=key, condition=condition, gsd_level=0, variance=0.7,
                n=len(selected), seeds=sorted(r['seed'] for r in selected),
                seed_labels_verified=sum(r['seed_verified'] for r in selected),
                historical_runs=sum(r['provenance']['kind'] == 'historical_import' for r in selected),
                alpha_pref=moments([r['alpha_fit']['alpha'] for r in selected]),
                alpha_identified_runs=sum(r['alpha_fit']['identified'] for r in selected),
                alpha_boundary_runs=sum(r['alpha_fit']['identified'] and
                                        r['alpha_fit']['alpha_on_boundary'] for r in selected),
                macro={k: moments([r['macro'][k] for r in selected]) for k in ['poa', 'gpop']},
                opportunity_counts={g: sum(r['categories'][g]['opportunities'] for r in selected)
                                    for g in GROUPS},
                categories={g: moments([r['categories'][g]['excess_rate'] for r in selected])
                            for g in GROUPS},
            ))
    return rows


def build(root, data, out):
    sources = inventory(root, data)
    cache_path = out / 'alpha_results.json'
    old = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cache = ({r['source']: r for r in old['runs']}
             if old.get('specification') == SPECIFICATION else {})
    previous_path = HERE / 'gsd0' / 'alpha_results.json'
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    pool = ({r['trajectory_sha256']: r for r in previous['runs']
             if r.get('trajectory_sha256')}
            if previous.get('specification') == SPECIFICATION else {})
    runs, records = [], []
    for i, source in enumerate(sources, 1):
        run = compute_run(root, source['model_key'], source['seed'], source['condition'],
                          root / source['source'], gsd_level=0,
                          model_label=source['model'], temporary_substitution=False)
        run.update({key: source[key] for key in
                    ['variance', 'seed_verified', 'seed_provenance', 'provenance']})
        reported = source['provenance'].get('recorded_decisions')
        if reported is not None and reported != run['decisions']:
            raise ValueError(f'Completion count mismatch: {run["source"]}')
        for stats in run['categories'].values():
            stats['excess_rate'] = (stats['conditional_rate'] - stats['uniform_baseline_mean']
                                    if stats['opportunities'] else None)
        record = fit_alpha(run, root, cache, pool)
        run['alpha_fit'] = record['fit']
        runs.append(run)
        records.append(record)
        write_json(cache_path, dict(specification=SPECIFICATION, runs=records))
        print(f'{i:2}/{len(sources)} {run["model"]} seed{run["seed"]} '
              f'{run["condition"]}: alpha={run["alpha_fit"]["alpha"]}', flush=True)
    payload = dict(
        schema_version=5, gsd_level=0, variance=0.7, zero_policy=ZERO_POLICY,
        scope='Uploaded GSD=0, variance0.7; 11 models and three archived runs per board condition.',
        units='Category excess is stored in probability units; table values are percentage points.',
        aggregation='Equal-run means and sample SD (ddof=1); missing or unidentified values omitted by measure.',
        baseline='Uniform strict nonzero destination choices plus one stay; same category opportunity states.',
        n_runs=len(runs), n_decisions=sum(r['decisions'] for r in runs),
        n_behavioral_decisions=sum(r['behavioral_decisions'] for r in runs),
        n_excluded_zero_decisions=sum(r['excluded_zero_decisions'] for r in runs),
        n_historical_runs=sum(r['provenance']['kind'] == 'historical_import' for r in runs),
        n_new_validated_runs=sum(r['provenance']['kind'] == 'new_validated_run' for r in runs),
        alpha_specification=SPECIFICATION,
        alpha_unidentified_runs=[r['source'] for r in runs if not r['alpha_fit']['identified']],
        source_inventory=sources, runs=runs, report_only_rows=[], summary=summarize(runs),
        historical_note=('Sixteen runs were already present in the upload; original legacy seed and '
                         'temperature metadata are incomplete. Their imported labels are retained '
                         'without treating the original source copies as extra replications.'),
    )
    attach_welfare_recovery(payload)
    write_json(out / 'excess_choice_results.json', payload)
    print(f'Saved {out / "excess_choice_results.json"}', flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path, default=HERE / 'gsd0_multiseed')
    args = parser.parse_args()
    root = project_root(args.project_root)
    data = args.data.resolve() if args.data else root / 'Data' / 'gsd0_experiment_runs'
    build(root, data, args.out.resolve())


if __name__ == '__main__':
    main()
