"""Reconstruct human choice menus from pre-action logs; fit alpha,T without gamma.
Run from any directory with the package's numpy/scipy requirements installed.
Raw participant identifiers are not exported. Sessions are never pooled across resets.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE
sys.path.insert(0, str(PACKAGE.parent / 'reinforcement_learning/Code_modification/alpha_calculation_code/outputs'))
from fit_temperature import fit_temperature


def array(text):
    return np.fromstring(text.strip().strip('[]').replace(',', ' '), sep=' ')


def utility(counts):
    density = np.clip(np.asarray(counts) / 22, 1e-6, 1-1e-6)
    return np.where(density <= .5, 2*density, 1.5-density)


def reconstruct(path):
    sessions = []
    expected = None
    for record, row in enumerate(csv.DictReader(path.open(encoding='utf-8')), 1):
        counts = array(row['occupied'])
        assert counts.shape == (9,) and np.all(counts == counts.astype(int))
        assert np.all((counts >= 0) & (counts <= 22))
        assert np.allclose(array(row['densities']), counts/22, atol=1e-7)
        if row['student_id'] == 'SYSTEM_RESET':
            sessions.append({'initial_population': counts.astype(int).tolist(), 'events': []})
            expected = counts.copy()
            continue
        assert np.array_equal(counts, expected), f'State continuity failed: {record}'
        origin, chosen = int(row['from_idx']), int(row['to_idx'])
        assert counts[origin] > 0
        old_u = utility(counts)[origin]
        old_U = float(counts @ utility(counts))
        assert np.isclose(float(row['u']), old_u, atol=1e-7)
        assert np.isclose(float(row['U']), old_U, atol=1e-7)
        candidates = []
        for target in range(9):
            if target != origin and counts[target] >= 22:
                continue
            after = counts.copy()
            after[origin] -= 1
            after[target] += 1
            candidates.append({'target': target,
                               'delta_self': float(utility(after)[target]-old_u),
                               'delta_system': float(after @ utility(after)-old_U)})
        assert chosen in [c['target'] for c in candidates]
        sessions[-1]['events'].append({'round': int(row['turn']), 'from_block': origin,
                                     'to_block': chosen, 'candidates': candidates})
        expected = counts.copy()
        expected[origin] -= 1
        expected[chosen] += 1
    return sessions


def main():
    destination = PACKAGE / 'results/temperature_sensitivity'
    destination.mkdir(exist_ok=True)
    results, summary = [], []
    for condition, name in [('no_bbs','无留言板.csv'), ('with_bbs','有留言板.csv')]:
        source = ROOT / 'data' / name
        for index, session in enumerate(reconstruct(source), 1):
            initialization = 'high_variance' if index == 2 else 'lower_variance'
            result = {'condition': condition, 'session': index, 'initialization': initialization,
                      'initial_population': session['initial_population'], 'capacity': 22,
                      'population': sum(session['initial_population']),
                      'source': str(source.relative_to(ROOT)),
                      'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                      'audit': 'All pre-action states, transitions, logged utilities and legal choices verified.'}
            for scope in ['all_rounds','first_round']:
                events = session['events'] if scope == 'all_rounds' else [e for e in session['events'] if e['round']==0]
                fit = fit_temperature(events)
                assert fit['optimizer_success'] and fit['identified']
                result[scope] = fit
                summary.append(dict(condition=condition, initialization=initialization, scope=scope,
                                    **{key:fit[key] for key in ['alpha','temperature','n_decisions','n_stays','observed_stay_fraction','predicted_stay_fraction','status']}))
            results.append(result)
    (destination/'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n')
    with (destination/'summary.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    for row in summary:
        print(json.dumps(row))

if __name__ == '__main__':
    main()
