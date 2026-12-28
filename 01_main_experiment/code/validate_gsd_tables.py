"""Independently audit saved GSD=0/2 tables without recomputing their fits.

Uses only the Python standard library. One legacy raw run per GSD level is
replayed independently for both macro endpoints and strict choice counts.
Run after gsd_tables.py: python validate_gsd_tables.py --project-root /path/to/project
"""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = {
    'altruistic': {'Altruistic Sacrifice'},
    'win_win': {'Win-Win'},
    'pro_social': {'Altruistic Sacrifice', 'Win-Win'},
    'egoistic': {'Selfish Gain'},
    'lose_lose': {'Lose-Lose'},
    'anti_social': {'Selfish Gain', 'Lose-Lose'},
}
STRICT = {'Altruistic Sacrifice', 'Win-Win', 'Selfish Gain', 'Lose-Lose'}
CORE = {'deepseek-reasoner', 'gemini-2.5-pro', 'qwen3-8b', 'qwen3-32b',
        'o3-mini', 'claude-sonnet-4-6'}
EXTRA = {'gpt-5.6-luna', 'claude-opus-4-8', 'gpt-5.6-sol'}
MISSING = {'qwen2.5-32b-instruct', 'glm-4.7', 'gpt-5.6-terra'}
SELFISH = 1 / (1 + math.sqrt(1 / 3))
# Fingerprints captured before creating the two condition-specific exports.
MAIN_OUTPUT_SHA256 = {
    'conditional_probability_results.json': '34240309d7893f95961a15d0dd08962d61e45b2a34bc6f40dccda422ccff209c',
    'conditional_probability.png': '65647a91dec7488357f48cd46235b7bafadb3d7b99e1361f2fa28fd1419feb54',
    'excess_choice_results.json': '42792893009cb315013ab7f36b8eeb3b5d6202818b5e8c499f826641dd2b070b',
    'excess_choice.png': '9be2b2f7b5e78fffc9e0ab6ca6b4370b761f7519931ac137526fe0429c18e32f',
    'alpha_results.json': '886154e193d0c985db0b4ccbc96298ec8b2b33dc72ce2d9187f7cb8fca8cf381',
    'reference_results.json': 'a6c376c1be8ad333af284047dc7ba756efaaa022520e23d57fa7f3764c827326',
}


def equivalent(a, b):
    """Compare nested numeric exports without mistaking float noise for change."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11)
    return a == b


def moments(values):
    values = [v for v in values if v is not None]
    return {'n': len(values), 'mean': statistics.mean(values) if values else None,
            'sd': statistics.stdev(values) if len(values) > 1 else None}


def recovery(poa):
    return (poa - SELFISH) / (1 - SELFISH)


def raw_replay(root, run):
    """Reconstruct a legacy run directly; imports no production computations."""
    source = root / run['source']
    state_bytes = (source / 'simulation_state.json').read_bytes()
    state = json.loads(state_bytes)
    paths = sorted((source / 'trajectories').glob('R*.json'), key=lambda p: int(p.stem[1:]))
    assert len(paths) == 225, 'Raw replay requires 225 trajectories.'
    digest = hashlib.sha256(state_bytes)
    histories = []
    actions = Counter()
    category_counts = {g: {'opportunities': 0, 'selected': 0, 'uniform_baseline_sum': 0.0}
                       for g in GROUPS}
    decisions = moves = excluded = excluded_options = 0
    first_step_agent_ids = {}

    def utility(n):
        return 2 * n / 50 if n <= 25 else 1.5 - n / 50

    def sign(value):
        return 1 if value > 1e-9 else -1 if value < -1e-9 else 0

    strict_names = {(1, 1): 'Win-Win', (1, -1): 'Selfish Gain',
                    (-1, 1): 'Altruistic Sacrifice', (-1, -1): 'Lose-Lose'}
    for path in paths:
        raw = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(raw)
        trajectory = json.loads(raw)
        history = trajectory['migration_history']
        assert history and len({h['step'] for h in history}) == len(history)
        histories.append(history)
        agent_id = trajectory['agent_profile']['agent_id']
        for decision in history:
            decisions += 1
            first_step_agent_ids.setdefault(decision['step'], []).append(agent_id)
            context = decision['context']
            state_menu = context.get('true_block_state') or context['options_considered']
            population = {str(k): int(v['population']) for k, v in state_menu.items()}
            assert len(population) == 9 and sum(population.values()) == 225
            assert all(0 <= p <= 50 for p in population.values())
            origin = str(decision['from_block'])
            p = population[origin]
            assert p > 0
            menu = {}
            for key in context['options_considered']:
                target = str(key)
                q = population[target]
                if target == origin or q >= 50:
                    continue
                private_change = utility(q + 1) - utility(p)
                public_change = ((p - 1) * utility(p - 1) + (q + 1) * utility(q + 1)
                                 - p * utility(p) - q * utility(q))
                menu[target] = strict_names.get((sign(private_change), sign(public_change)), 'zero')
            excluded_options += sum(category == 'zero' for category in menu.values())
            is_move = decision['decision'] == 'move'
            if is_move:
                moves += 1
                category = menu[str(decision['to_block'])]
                if category != 'zero':
                    assert category == decision['action_type'], 'Raw chosen category does not match utilities.'
                else:
                    assert decision['action_type'] not in STRICT
                    excluded += 1
                    actions[decision['action_type']] += 1
                    continue
            else:
                assert decision['from_block'] == decision['to_block']
            actions[decision['action_type']] += 1
            strict_menu = [category for category in menu.values() if category != 'zero']
            for group, members in GROUPS.items():
                k = sum(category in members for category in strict_menu)
                if k:
                    category_counts[group]['opportunities'] += 1
                    category_counts[group]['selected'] += int(is_move and decision['action_type'] in members)
                    category_counts[group]['uniform_baseline_sum'] += k / (len(strict_menu) + 1)

    max_step = max(h['step'] for history in histories for h in history)
    endpoint = state.get('convergence_step')
    if endpoint is None or endpoint < 0:
        endpoint = max_step
    assert 0 <= endpoint <= max_step
    residents = Counter()
    for history in histories:
        location = history[0]['from_block']
        for decision in sorted(history, key=lambda h: h['step']):
            if decision['step'] <= endpoint:
                location = decision['to_block']
        residents[str(location)] += 1
    populations = [residents.get(str(i), 0) for i in range(9)]
    assert sum(populations) == 225 and max(populations) <= 50
    poa = sum(n * utility(n) for n in populations) / 225
    gpop = sum(abs(n - m) for n in populations for m in populations) / (2 * 9 * 225)
    first_step = min(first_step_agent_ids)
    return {
        'source': run['source'], 'source_sha256': digest.hexdigest(),
        'decisions': decisions, 'moves': moves, 'excluded_zero_decisions': excluded,
        'behavioral_decisions': decisions - excluded, 'excluded_zero_options': excluded_options,
        'last_recorded_step': max_step, 'macro_evaluation_step': endpoint,
        'first_recorded_step': first_step,
        'first_round_decisions': len(first_step_agent_ids[first_step]),
        'first_round_unique_agents': len(set(first_step_agent_ids[first_step])),
        'macro': {'populations': populations, 'poa': poa, 'gpop': gpop,
                  'welfare_recovery': recovery(poa)},
        'categories': category_counts, 'action_counts': dict(actions),
    }


def audit_level(root, out_root, level, main, main_hashes):
    folder = out_root / f'gsd{level}'
    payload = json.loads((folder / 'excess_choice_results.json').read_text())
    checks = []
    concerns = []

    def check(name, passed, detail=None):
        record = {'name': name, 'passed': bool(passed)}
        if detail is not None:
            record['detail'] = detail
        checks.append(record)

    runs = payload['runs']
    llm_rows = [row for row in payload['summary'] if not row.get('reference')]
    refs = [row for row in payload['summary'] if row.get('reference')]
    pairs = {(key, condition) for key in CORE | EXTRA for condition in ['Absent', 'Present']}
    missing_pairs = {(key, condition) for key in MISSING for condition in ['Absent', 'Present']}
    check('18 expected raw runs', len(runs) == 18 and
          {(r['model_key'], r['condition']) for r in runs} == pairs)
    check('24 LLM rows and 3 references', len(llm_rows) == 24 and len(refs) == 3)
    check('24 source-inventory rows', len(payload['source_inventory']) == 24 and
          sum(item['available'] for item in payload['source_inventory']) == 18)
    check('Unique raw sources', len({r['source'] for r in runs}) == len(runs))
    check('Own GSD level and var0.7 only', payload['gsd_level'] == level and
          all(r['gsd_level'] == level and f'var0.7_gsd{level}' in r['source'] and
              'varrandom' not in r['source'] and not r.get('temporary_substitution') for r in runs))
    check('Legacy seeds unknown and supplementary seeds explicit',
          all(r['seed'] is None if r['model_key'] in CORE else r['seed'] == 42 for r in runs))
    check('Main statistical definitions preserved',
          payload['zero_policy'] == main['zero_policy'] and
          payload['alpha_specification'] == main['alpha_specification'] and
          equivalent(payload['welfare_recovery_specification'], main['welfare_recovery_specification']))
    for key in ['decisions', 'behavioral_decisions', 'excluded_zero_decisions']:
        check(f'Total {key} equals sum of runs', payload[f'n_{key}'] == sum(r[key] for r in runs))
    check('Total n_runs', payload['n_runs'] == len(runs))
    for run in runs:
        label = f"{run['model_key']} / {run['condition']}"
        check(f'{label}: strict counts',
              run['decisions'] == run['behavioral_decisions'] + run['excluded_zero_decisions'] and
              0 <= run['excluded_zero_decisions'] <= run['moves'] <= run['decisions'] and
              all(0 <= values['selected'] <= values['opportunities'] <= run['behavioral_decisions']
                  for values in run['categories'].values()))
        check(f'{label}: union selected and baseline counts',
              all(equivalent(run['categories'][union][field],
                             run['categories'][a][field] + run['categories'][b][field])
                  for union, a, b in [('pro_social', 'altruistic', 'win_win'),
                                      ('anti_social', 'egoistic', 'lose_lose')]
                  for field in ['selected', 'uniform_baseline_sum']))
        rates_ok = True
        for values in run['categories'].values():
            n = values['opportunities']
            expected = {'conditional_rate': values['selected'] / n if n else None,
                        'uniform_baseline_mean': values['uniform_baseline_sum'] / n if n else None,
                        'excess_rate': (values['selected'] - values['uniform_baseline_sum']) / n if n else None}
            rates_ok &= all(equivalent(values[field], value) for field, value in expected.items())
            rates_ok &= values['excess_rate'] is None or -1 <= values['excess_rate'] <= 1
        check(f'{label}: matching category denominators and excess rates', rates_ok)
        check(f'{label}: run welfare recovery',
              equivalent(run['macro']['welfare_recovery'], recovery(run['macro']['poa'])))
        fit = run['alpha_fit']
        check(f'{label}: first-round alpha definition and diagnostics',
              fit['n_decisions'] == 225 and fit['optimizer_success'] and fit['identified'] and
              fit['alpha'] is not None and 0 <= fit['alpha'] <= 1 and
              not fit.get('beta_fixed', False) and fit['all_candidates_and_stays_included'] and
              fit['alpha_allowed_range'] == [0, 1] and fit.get('contrast_rank') == 3)
        if not fit.get('independent_check_success'):
            concerns.append({'run': label,
                             'concern': 'Independent convex fit did not report success; main optimizer success does not establish that extra check.',
                             'independent_nll_difference': fit.get('independent_nll_difference')})
        elif fit.get('independent_nll_difference', 0) < -1e-5:
            concerns.append({'run': label, 'concern': 'Independent convex fit obtained lower loss; review optimizer-resolution metadata.',
                             'independent_nll_difference': fit['independent_nll_difference']})

    unavailable = [row for row in llm_rows if row.get('unavailable')]
    check('Six explicitly unavailable model/board rows', len(unavailable) == 6 and
          {(r['model_key'], r['condition']) for r in unavailable} == missing_pairs)
    for row in llm_rows:
        selected = [r for r in runs if (r['model_key'], r['condition']) ==
                    (row['model_key'], row['condition'])]
        label = f"{row['model_key']} / {row['condition']}"
        expected = {'macro': {key: moments([r['macro'][key] for r in selected])
                              for key in ['poa', 'gpop', 'welfare_recovery']},
                    'categories': {key: moments([r['categories'][key]['excess_rate'] for r in selected])
                                   for key in GROUPS},
                    'alpha_pref': moments([r['alpha_fit']['alpha'] for r in selected])}
        check(f'{label}: unweighted moments and SD convention', row['n'] == len(selected) and
              all(equivalent(row[key], value) for key, value in expected.items()))
        check(f'{label}: opportunity totals and alpha-boundary counts',
              all(row['opportunity_counts'][key] ==
                  (sum(r['categories'][key]['opportunities'] for r in selected) if selected else None)
                  for key in GROUPS) and
              row['alpha_boundary_runs'] == sum(r['alpha_fit']['alpha_on_boundary'] for r in selected))
        if not selected:
            check(f'{label}: no fabricated unavailable measures', row['n'] == 0 and
                  row['unavailable_reason'] and all(value == {'n': 0, 'mean': None, 'sd': None}
                                                  for value in [*row['macro'].values(), *row['categories'].values(), row['alpha_pref']]))

    main_refs = {(r['model'], r['condition']): r for r in main['summary'] if r.get('reference')}
    reference_match = {(r['model'], r['condition']) for r in refs} == set(main_refs)
    for ref in refs:
        ref = {key: value for key, value in ref.items()
               if key not in {'gsd_level', 'gsd_independent_reference'}}
        reference_match &= equivalent(ref, main_refs.get((ref['model'], ref['condition'])))
    check('References copied exactly except new GSD metadata', reference_match and
          equivalent(payload['reference_baselines'], main['reference_baselines']))
    check('Reference provenance matches unchanged main JSON',
          payload['reference_provenance']['source_sha256'] == MAIN_OUTPUT_SHA256['excess_choice_results.json'])
    check('Main outputs unchanged', main_hashes == MAIN_OUTPUT_SHA256, main_hashes)
    shared = []
    if level == 2:
        main_by_source = {r['source']: r for r in main['runs']}
        fields = ['decisions', 'moves', 'excluded_zero_decisions', 'behavioral_decisions',
                  'excluded_zero_options', 'last_recorded_step', 'macro_evaluation_step',
                  'macro', 'categories', 'alpha_fit', 'source_sha256', 'seed']
        for run in runs:
            if run['model_key'] in {'gpt-5.6-luna', 'claude-opus-4-8'}:
                previous = main_by_source.get(run['source'])
                passed = previous is not None and all(equivalent(run[k], previous[k]) for k in fields)
                check(f"Shared GSD=2 source matches main: {run['model_key']} / {run['condition']}", passed)
                shared.append(run['source'])
        check('All four shared GSD=2 sources checked', len(shared) == 4)

    sample = next(r for r in runs if r['model_key'] == 'deepseek-reasoner' and r['condition'] == 'Absent')
    raw = raw_replay(root, sample)
    raw_fields = ['source_sha256', 'decisions', 'moves', 'excluded_zero_decisions',
                  'behavioral_decisions', 'excluded_zero_options', 'last_recorded_step', 'macro_evaluation_step', 'macro']
    check('Independent raw macro replay and fingerprint', all(equivalent(raw[key], sample[key]) for key in raw_fields))
    check('Independent raw strict-category counts', all(equivalent(raw['categories'][group][field], sample['categories'][group][field])
          for group in GROUPS for field in ['opportunities', 'selected', 'uniform_baseline_sum']))
    check('Independent replay verifies complete first round', raw['first_round_decisions'] == raw['first_round_unique_agents'] == 225)
    result = {
        'gsd_level': level, 'passed': all(c['passed'] for c in checks),
        'checks_passed': sum(c['passed'] for c in checks), 'checks_total': len(checks),
        'concerns': concerns, 'checks': checks,
        'measured_counts': {key: payload[key] for key in ['n_runs', 'n_decisions', 'n_behavioral_decisions', 'n_excluded_zero_decisions']},
        'llm_rows': len(llm_rows), 'reference_rows': len(refs), 'unavailable_rows': len(unavailable),
        'independent_raw_replay': raw, 'shared_main_gsd2_sources': shared,
        'method': 'Saved-result consistency checks; independent raw replay of one legacy run per level; no API calls or fit recomputation.',
    }
    destination = folder / 'validation.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"GSD={level}: {result['checks_passed']}/{result['checks_total']} checks passed; {len(concerns)} concerns. Saved {destination}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=HERE.parents[1])
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--levels', nargs='+', type=int, choices=[0, 2], default=[0, 2])
    args = parser.parse_args()
    root = args.project_root.resolve()
    main_payload = json.loads((HERE / 'excess_choice_results.json').read_text())
    main_hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in MAIN_OUTPUT_SHA256}
    results = [audit_level(root, args.out, level, main_payload, main_hashes) for level in dict.fromkeys(args.levels)]
    if not all(result['passed'] for result in results):
        raise SystemExit('GSD validation failed. Read validation.json for the failed checks.')


if __name__ == '__main__':
    main()
