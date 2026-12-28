#!/usr/bin/env python3
"""Audit the existing table's paired board effects; standard library only.

No API calls and no preference refits. The bootstrap resamples complete paired
seeds, not decisions. It describes variation among the saved runs and does not
identify the effect of message content apart from the broader board condition.
"""
import csv
import hashlib
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ALPHA = ROOT / 'Code_modification/social_choice_export/alpha_results.json'
EXCESS = ROOT / 'Code_modification/social_choice_export/excess_choice_results.json'
CATEGORIES = ('altruistic', 'win_win', 'pro_social', 'egoistic', 'lose_lose', 'anti_social')


def mean(xs):
    return st.mean(xs) if xs else None


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else None


def percentile(sorted_xs, p):
    t = (len(sorted_xs) - 1) * p
    i = int(t)
    return sorted_xs[i] + (t - i) * (sorted_xs[min(i + 1, len(sorted_xs) - 1)] - sorted_xs[i])


def bootstrap(differences, rng):
    if len(differences) < 2:
        return (None, None)
    n = len(differences)
    samples = sorted(sum(rng.choice(differences) for _ in range(n)) / n for _ in range(20000))
    return percentile(samples, .025), percentile(samples, .975)


def main():
    alpha = json.loads(ALPHA.read_text())
    excess = json.loads(EXCESS.read_text())
    aruns = {(r['model'], r['condition'], r['seed']): r for r in alpha['runs']}
    eruns = {(r['model'], r['condition'], r['seed']): r for r in excess['runs']}
    assert len(aruns) == len(alpha['runs']) == len(eruns) == len(excess['runs']) == 112
    assert aruns.keys() == eruns.keys()
    grouped = defaultdict(lambda: defaultdict(dict))
    for key, r in aruns.items():
        e = eruns[key]
        assert r['fit']['alpha'] == e['alpha_fit']['alpha']
        assert r['source'] == e['source']
        assert r['gsd_level'] == e['gsd_level']
        grouped[r['model']][r['condition']][r['seed']] = r
    rows, paired_rows = [], []
    rng = random.Random(20261004)
    for model, conditions in grouped.items():
        absent, present = conditions['Absent'], conditions['Present']
        assert absent.keys() == present.keys(), (model, absent.keys(), present.keys())
        seeds = sorted(absent)
        a = [absent[s]['fit']['alpha'] for s in seeds]
        b = [present[s]['fit']['alpha'] for s in seeds]
        diffs = [y - x for x, y in zip(a, b)]
        low, high = bootstrap(diffs, rng)
        row = {'model': model, 'n_paired_seeds': len(seeds), 'seeds': ','.join(map(str, seeds)),
               'gsd_level': absent[seeds[0]]['gsd_level'],
               'supplemental_gsd2': any(absent[s]['gsd_level'] != 1 for s in seeds),
               'alpha_absent_mean': mean(a), 'alpha_absent_sd': sd(a),
               'alpha_present_mean': mean(b), 'alpha_present_sd': sd(b),
               'alpha_difference_mean': mean(diffs), 'alpha_difference_sd': sd(diffs),
               'alpha_difference_median': st.median(diffs),
               'alpha_difference_bootstrap95_low': low, 'alpha_difference_bootstrap95_high': high,
               'alpha_seed_increases': sum(d > 0 for d in diffs),
               'alpha_seed_decreases': sum(d < 0 for d in diffs)}
        for fit_key in ('beta', 'gamma_stay', 'mean_log_loss', 'in_sample_top1_accuracy'):
            for condition, by_seed in [('absent', absent), ('present', present)]:
                vals = [by_seed[s]['fit'][fit_key] for s in seeds]
                row[f'{fit_key}_{condition}_mean'] = mean(vals)
        for metric in ('poa', 'gpop', 'welfare_recovery'):
            for condition in ('Absent', 'Present'):
                vals = [eruns[(model, condition, s)]['macro'][metric] for s in seeds]
                row[f'{metric}_{condition.lower()}_mean'] = mean(vals)
        for category in CATEGORIES:
            for metric in ('conditional_rate', 'excess_rate', 'opportunities', 'selected'):
                for condition in ('Absent', 'Present'):
                    vals = [eruns[(model, condition, s)]['categories'][category][metric] for s in seeds]
                    vals = [v for v in vals if v is not None]
                    row[f'{category}_{metric}_{condition.lower()}_mean'] = mean(vals)
        for s, d in zip(seeds, diffs):
            pr = {'model': model, 'seed': s, 'gsd_level': absent[s]['gsd_level'],
                  'alpha_absent': absent[s]['fit']['alpha'], 'alpha_present': present[s]['fit']['alpha'],
                  'alpha_difference': d, 'source_absent': absent[s]['source'], 'source_present': present[s]['source']}
            for condition, by_seed in [('Absent', absent), ('Present', present)]:
                for key in ('beta', 'gamma_stay', 'alpha_on_boundary', 'nuisance_on_boundary', 'identified'):
                    pr[f'{key}_{condition.lower()}'] = by_seed[s]['fit'][key]
            paired_rows.append(pr)
        rows.append(row)
    for filename, values in [('alpha_summary.csv', rows), ('alpha_paired_seeds.csv', paired_rows)]:
        with (OUT / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    payload = {
        'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ALPHA, EXCESS)},
        'scope': '112 existing LLM runs; 56 pairs, including 2 supplemental GSD2 pairs. No new model calls.',
        'alpha_specification': alpha['specification'],
        'aggregation': 'Equal weight per seed. Sample SD is across saved runs. Paired differences are present minus absent.',
        'bootstrap': '20,000 paired-seed resamples, Random(20261004), linear percentile 95% interval; descriptive, not a causal identification test. None for n=1.',
        'behavioral_window': 'All recorded decisions under the existing main-table zero-change exclusion policy; not the first-round alpha window.',
        'macro_window': 'Existing main-table recorded convergence step; normalized welfare is stored under the legacy key poa.',
        'limitations': [
            'Condition-specific trajectories diverge, so menus and opportunities differ; these are not same-scene treatment effects.',
            'The board condition bundles actual messages/likes with board-specific instructions and a prosocial output example.',
            'Alpha is jointly fitted with beta and a stay intercept and is not the proportion of altruistic moves.',
            'GSD2 Luna and Opus are supplemental one-seed runs; Terra has no alpha because its raw trajectories are unavailable.',
            'Current prompt source has no model-specific branch in the main GSD prompt constructor, but historical raw prompts are not verified by this script.',
        ],
        'rows': rows,
        'paired_seeds': paired_rows,
        'terra_report_only': [r for r in excess['report_only_rows'] if 'Terra' in r['model']],
    }
    (OUT / 'alpha_summary.json').write_text(json.dumps(payload, indent=2) + '\n')
    for row in rows:
        low, high = row['alpha_difference_bootstrap95_low'], row['alpha_difference_bootstrap95_high']
        ci = 'NA' if low is None else f'[{low:+.4f}, {high:+.4f}]'
        print(f"{row['model']:28} n={row['n_paired_seeds']:2} "
              f"alpha {row['alpha_absent_mean']:.4f} -> {row['alpha_present_mean']:.4f} "
              f"diff={row['alpha_difference_mean']:+.4f} CI={ci} "
              f"increases={row['alpha_seed_increases']}/{row['n_paired_seeds']}")
    print(f'Validated all 112 alpha fits against main-table data; wrote {OUT}')


if __name__ == '__main__':
    main()
