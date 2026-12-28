"""Human benchmark from the second game in each condition, using the archived estimator."""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / 'reinforcement_learning/Code_modification'
sys.path.insert(0, str(SHARED / 'social_choice_export'))
sys.path.insert(0, str(SHARED / 'alpha_calculation_code/outputs'))
from conditional_probability import GROUPS, STRICT_CATEGORIES, classify
from fit_fixed_beta import compare_fits
from run_human_alpha import reconstruct, utility


def main():
    root = ROOT
    sources = [root / 'data' / name for name in ['无留言板.csv', '有留言板.csv']]
    signature = {'files': {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    human_runs = []
    for condition, source in zip(['Absent', 'Present'], sources):
        sessions = reconstruct(source)
        if len(sessions) != 2:
            raise ValueError(f'Expected two human sessions in {source}')
        # Session 2 is the archived high-variance treatment; do not pool resets.
        session = sessions[1]
        initial = session['initial_population']
        if initial not in [[4,7,4,14,15,15,11,22,7], [4,7,4,14,15,14,11,22,7]]:
            raise ValueError(f'Unexpected high-variance initial state: {initial}')
        events = session['events']
        populations = np.array(initial, dtype=int)
        n = int(populations.sum())
        stats = {g: dict(opportunities=0, selected=0, uniform_baseline_sum=0.0) for g in GROUPS}
        excluded = Counter()
        for e in events:
            populations[e['from_block']] -= 1
            populations[e['to_block']] += 1
            menu = {c['target']: classify(c['delta_self'], c['delta_system'])
                    for c in e['candidates'] if c['target'] != e['from_block']}
            moved = e['from_block'] != e['to_block']
            selected = menu[e['to_block']] if moved else 'Stay'
            if moved and selected not in STRICT_CATEGORIES:
                excluded[selected] += 1
                continue
            menu = {target: category for target,category in menu.items() if category in STRICT_CATEGORIES}
            counts = Counter(menu.values())
            for g,members in GROUPS.items():
                k = sum(counts[c] for c in members)
                if k:
                    stats[g]['opportunities'] += 1
                    stats[g]['selected'] += int(selected in members)
                    stats[g]['uniform_baseline_sum'] += k/(len(menu)+1)
        for s in stats.values():
            opportunities = s['opportunities']
            s['conditional_rate'] = s['selected']/opportunities if opportunities else None
            s['uniform_baseline_mean'] = s['uniform_baseline_sum']/opportunities if opportunities else None
            s['excess_rate'] = s['conditional_rate']-s['uniform_baseline_mean'] if opportunities else None

        first = min(e['round'] for e in events)
        first_events = [e for e in events if e['round']==first]
        fitted = compare_fits(first_events)['free_beta']
        if not fitted['optimizer_success'] or not fitted['identified']:
            raise ValueError(f'Unresolved human alpha: {condition}')
        # Exact finite-population optimum, accounting for N=98 in the board session.
        dp = {0: 0.0}
        for _ in range(9):
            new = {}
            for total,best in dp.items():
                for count in range(23):
                    if total+count <= n:
                        value = best+count*float(utility(np.array([count]))[0])
                        new[total+count] = max(new.get(total+count, -float('inf')), value)
            dp = new
        welfare = float(populations @ utility(populations))
        macro = dict(poa=welfare/dp[n],
                     gpop=float(np.abs(populations[:,None]-populations).sum()/(2*9*n)),
                     populations=populations.tolist(), welfare=welfare, optimal_welfare=dp[n],
                     mean_individual_utility=welfare/n)
        human_runs.append(dict(model='Human [H=22]', condition=condition, session=2,
                               initialization='high_variance', capacity=22, population=n,
                               source=source.relative_to(root).as_posix(),
                               source_sha256=signature['files'][source.relative_to(root).as_posix()],
                               initial_population=initial, decisions=len(events),
                               behavioral_decisions=len(events)-sum(excluded.values()),
                               excluded_zero_decisions=sum(excluded.values()), excluded_categories=dict(excluded),
                               macro=macro, categories=stats, alpha_fit=fitted,
                               endpoint='Final logged state; PoA uses exact discrete optimum for observed population.',
                               audit='Pre-action states, transitions, legal choices and logged utilities checked; no participant identifiers exported.'))
        print(f"Human {condition}: {len(events)} decisions, alpha={fitted['alpha']:.4f}, PoA={macro['poa']:.4f}", flush=True)

    reference = json.loads((root / 'results/reported_reference_rows.json').read_text())
    for run, target in zip(human_runs, reference):
        selfish = 1 / (1 + (1/3)**0.5)
        R = (run['macro']['poa']-selfish)/(1-selfish)
        assert math.isclose(R, target['macro']['welfare_recovery']['mean'], abs_tol=1e-8)
        assert math.isclose(run['alpha_fit']['alpha'],target['alpha_pref']['mean'],abs_tol=1e-4)
        for group, expected in target['categories'].items():
            assert math.isclose(run['categories'][group]['excess_rate'], expected['mean'], abs_tol=1e-9)
        print(f"{run['condition']}: N={run['population']} R={R:.4f}, alpha={run['alpha_fit']['alpha']:.4f}")
    (root/'results/reconstructed_reference_rows.json').write_text(json.dumps(human_runs,indent=2)+'\n')


if __name__ == '__main__':
    main()
