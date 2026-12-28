"""Offline opportunity/uptake and decision-menu alignment audit for Qwen3-8B.

Reads only previously audited no-message-board events; never calls a model API.
Outputs are deliberately separate from the existing exploratory cascade results.
"""
from __future__ import annotations

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from analyze_qwen import EPS, menus

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'qwen3_8b_no_board' / 'events.csv'
OUT = SOURCE.parent / 'systematic'
SEED = 20261003
BOOTSTRAPS = 20000
CATEGORIES = ('altruistic', 'win_win', 'egoistic', 'lose_lose', 'welfare_improving')
THRESHOLDS = ('improving_vs_stay', 'improving_full_menu', 'altruistic_vs_stay', 'altruistic_full_menu')
WINDOWS = {
    'first225_primary': (0, 225),
    'first450_common': (0, 450),
    'all_recorded_sensitivity': (0, 100000),
    'first75_phase': (0, 75),
    'middle75_phase': (75, 150),
    'last75_phase': (150, 225),
    'second_round_phase': (225, 450),
}
FILTERS = ('all_decisions', 'active_state_U_below_225', 'moving_decisions_only')


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def weak_best_threshold(candidates, alternatives):
    """Smallest alpha in [0,1] making any candidate a weak score maximizer.

    Each score is ds + alpha*(du-ds). Solve every candidate's intersection
    of linear pairwise inequalities exactly, then take the earliest interval.
    None means that no candidate can be optimal anywhere in [0,1].
    """
    feasible = []
    for x in candidates:
        lower, upper = 0., 1.
        for y in alternatives:
            intercept = x['ds'] - y['ds']
            slope = (x['du'] - x['ds']) - (y['du'] - y['ds'])
            if abs(slope) < EPS:
                if intercept < -EPS:
                    lower, upper = 2., 1.
                    break
            elif slope > 0:
                lower = max(lower, -intercept / slope)
            else:
                upper = min(upper, -intercept / slope)
        if lower <= upper + EPS and lower <= 1 + EPS and upper >= -EPS:
            feasible.append(max(0., min(1., lower)))
    return min(feasible) if feasible else None


@lru_cache(maxsize=None)
def menu_audit(population, origin):
    menu = list(menus(population)[origin])
    stay = dict(ds=0., du=0., category='stay', target=origin)
    full = menu + [stay]
    positive = [x for x in menu if x['du'] > EPS]
    altruistic = [x for x in menu if x['category'] == 'altruistic']
    result = dict(menu_size=len(full), welfare_improving_options=len(positive),
                  max_delta_welfare=max(x['du'] for x in full))
    for c in CATEGORIES:
        xs = positive if c == 'welfare_improving' else [x for x in menu if x['category'] == c]
        result[c + '_menu_options'] = len(xs)
        result[c + '_uniform_full_menu'] = len(xs) / len(full)
    for prefix, candidates in [('improving', positive), ('altruistic', altruistic)]:
        result[prefix + '_candidate_exists'] = bool(candidates)
        result[prefix + '_vs_stay'] = weak_best_threshold(candidates, [stay])
        result[prefix + '_full_menu'] = weak_best_threshold(candidates, full)
        # At alpha=0, ties may include harmful moves or staying. Preserve this
        # distinction instead of interpreting threshold zero as guaranteed help.
        best_self = max(x['ds'] for x in full)
        private_best = [x for x in full if x['ds'] >= best_self - EPS]
        result[prefix + '_all_private_best_are_candidates'] = bool(candidates) and all(x in candidates for x in private_best)
    if positive:
        assert result['improving_vs_stay'] is not None
        assert result['improving_full_menu'] is not None
        assert result['improving_full_menu'] + EPS >= result['improving_vs_stay']
    return result


def selected(rows, window, filt):
    lower, upper = WINDOWS[window]
    rows = [r for r in rows if lower <= r['global_index'] < upper]
    if filt == 'active_state_U_below_225':
        rows = [r for r in rows if r['welfare_before'] < 225 - EPS]
    elif filt == 'moving_decisions_only':
        rows = [r for r in rows if r['category'] != 'stay']
    return rows


def is_chosen(row, category):
    return row['delta_welfare'] > EPS if category == 'welfare_improving' else row['category'] == category


def bootstrap_means(values, rng):
    values = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    if not np.any(np.isfinite(values)):
        return dict(mean=None, ci_low=None, ci_high=None, contributing_seeds=0)
    samples = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.nansum(samples, axis=1)[counts > 0] / counts[counts > 0]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(np.nanmean(values)), ci_low=float(lo), ci_high=float(hi),
                contributing_seeds=int(np.isfinite(values).sum()))


def threshold_bin(x, exists):
    if not exists:
        return 'no_candidate'
    if x is None:
        return 'never_optimal_on_0_to_1'
    if x <= EPS:
        return '0'
    for cutoff, name in [(0.1, '(0,0.1]'), (0.25, '(0.1,0.25]'), (0.5, '(0.25,0.5]'),
                         (0.75, '(0.5,0.75]'), (1., '(0.75,1]')]:
        if x <= cutoff + EPS:
            return name
    raise AssertionError(x)


def validate_thresholds(rows):
    """Check actual pairwise scores independently of interval construction."""
    stay = dict(ds=0., du=0.)
    costly = dict(ds=-1., du=1.)
    ww, ego = dict(ds=.2, du=.4), dict(ds=.8, du=-.4)
    assert abs(weak_best_threshold([costly], [stay]) - .5) < 1e-12
    assert abs(weak_best_threshold([ww], [stay, ww, ego]) - 3/7) < 1e-12
    assert weak_best_threshold([costly], [stay, costly, dict(ds=1., du=2.)]) is None
    unique = {(tuple(map(int, r['pre_populations'].split(';'))), r['source_block']) for r in rows}
    verified = 0
    for population, origin in unique:
        result = menu_audit(population, origin)
        full = list(menus(population)[origin]) + [stay]
        for prefix in ('improving', 'altruistic'):
            candidates = [x for x in full if x['du'] > EPS and (prefix == 'improving' or x['ds'] < -EPS)]
            for suffix, alternatives in [('vs_stay', [stay]), ('full_menu', full)]:
                threshold = result[prefix + '_' + suffix]
                if threshold is None:
                    continue
                def score(x, alpha):
                    return x['ds'] + alpha * (x['du'] - x['ds'])
                assert max(score(x, threshold) for x in candidates) >= max(score(x, threshold) for x in alternatives) - 1e-8
                if threshold > 1e-6:
                    below = threshold - 1e-6
                    assert max(score(x, below) for x in candidates) < max(score(x, below) for x in alternatives)
                verified += 1
    return dict(unique_actor_state_menus=len(unique), finite_thresholds_verified=verified,
                synthetic_threshold_checks=3, all_passed=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    raw = SOURCE.read_bytes()
    with SOURCE.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert r['condition'] == 'Absent'
        for k in ('seed', 'global_index', 'round', 'source_block', 'destination_block'):
            r[k] = int(r[k])
        for k in ('welfare_before', 'welfare_after', 'delta_self', 'delta_welfare'):
            r[k] = float(r[k])
        r.update(menu_audit(tuple(map(int, r['pre_populations'].split(';'))), r['source_block']))
        for c in CATEGORIES:
            assert not is_chosen(r, c) or r[c + '_menu_options'] > 0
    seeds = sorted(set(r['seed'] for r in rows))
    assert seeds == list(range(42, 53)) and len(rows) == 9450
    runs = {s: [r for r in rows if r['seed'] == s] for s in seeds}
    assert all(len([r for r in rs if r['global_index'] < 225]) == 225 for rs in runs.values())
    assert all(len([r for r in rs if r['global_index'] < 450]) == 450 for rs in runs.values())
    event_fields = ['seed', 'global_index', 'category', 'welfare_before', 'delta_self', 'delta_welfare',
                    'menu_size', 'welfare_improving_options', 'max_delta_welfare'] + list(menu_audit(tuple(map(int, rows[0]['pre_populations'].split(';'))), rows[0]['source_block']).keys())
    write_csv('opportunity_events.csv', [{k: r[k] for k in dict.fromkeys(event_fields)} for r in rows])

    rng = np.random.default_rng(SEED)
    per_seed, summaries, alpha_seed, alpha_summary, bins = [], [], [], [], []
    for window in WINDOWS:
        for filt in FILTERS:
            scope = {s: selected(rs, window, filt) for s, rs in runs.items()}
            pooled = [r for rs in scope.values() for r in rs]
            for c in CATEGORIES:
                group = []
                for seed, rs in scope.items():
                    available = [r for r in rs if r[c + '_menu_options'] > 0]
                    actions = sum(is_chosen(r, c) for r in rs)
                    n, e = len(rs), len(available)
                    action_rate = actions / n if n else None
                    exposure = e / n if n else None
                    uptake = actions / e if e else None
                    baseline = float(np.mean([r[c + '_uniform_full_menu'] for r in available])) if e else None
                    if n and e:
                        assert abs(action_rate - exposure * uptake) < 1e-12
                    elif n:
                        assert actions == 0
                    record = dict(window=window, filter=filt, category=c, seed=seed,
                                  decisions=n, exposed_decisions=e, chosen_actions=actions,
                                  action_rate=action_rate, exposure=exposure, conditional_uptake=uptake,
                                  conditional_uniform_full_menu=baseline,
                                  conditional_excess_vs_uniform=uptake-baseline if e else None)
                    group.append(record)
                    per_seed.append(record)
                n = sum(r['decisions'] for r in group)
                e = sum(r['exposed_decisions'] for r in group)
                a = sum(r['chosen_actions'] for r in group)
                record = dict(window=window, filter=filt, category=c, decisions=n, exposed_decisions=e,
                              chosen_actions=a, pooled_action_rate=a/n if n else None,
                              pooled_exposure=e/n if n else None, pooled_conditional_uptake=a/e if e else None,
                              identity_error=(a/n-(e/n)*(a/e)) if n and e else 0.)
                for metric in ('action_rate', 'exposure', 'conditional_uptake', 'conditional_uniform_full_menu', 'conditional_excess_vs_uniform'):
                    stats = bootstrap_means([r[metric] for r in group], rng)
                    record.update({metric + '_seed_' + k: v for k, v in stats.items()})
                summaries.append(record)

            for threshold in THRESHOLDS:
                prefix = threshold.split('_')[0]
                group = []
                for seed, rs in scope.items():
                    candidate = [r for r in rs if r[prefix + '_candidate_exists']]
                    finite = [r[threshold] for r in candidate if r[threshold] is not None]
                    record = dict(window=window, filter=filt, threshold=threshold, seed=seed,
                                  decisions=len(rs), candidate_decisions=len(candidate), feasible_decisions=len(finite),
                                  feasible_fraction=len(finite)/len(rs) if rs else None,
                                  candidate_fraction=len(candidate)/len(rs) if rs else None,
                                  conditional_mean=float(np.mean(finite)) if finite else None,
                                  conditional_median=float(np.median(finite)) if finite else None,
                                  conditional_p90=float(np.percentile(finite, 90)) if finite else None,
                                  conditional_zero_fraction=sum(x <= EPS for x in finite)/len(finite) if finite else None)
                    group.append(record)
                    alpha_seed.append(record)
                finite = [r[threshold] for r in pooled if r[threshold] is not None]
                record = dict(window=window, filter=filt, threshold=threshold, decisions=len(pooled),
                              candidate_decisions=sum(r[prefix + '_candidate_exists'] for r in pooled),
                              feasible_decisions=len(finite), pooled_conditional_mean=float(np.mean(finite)) if finite else None,
                              pooled_conditional_median=float(np.median(finite)) if finite else None,
                              pooled_conditional_p90=float(np.percentile(finite,90)) if finite else None)
                for metric in ('feasible_fraction', 'candidate_fraction', 'conditional_mean', 'conditional_median', 'conditional_p90', 'conditional_zero_fraction'):
                    stats = bootstrap_means([r[metric] for r in group], rng)
                    record.update({metric + '_seed_' + k: v for k,v in stats.items()})
                alpha_summary.append(record)
                labels = ('0', '(0,0.1]', '(0.1,0.25]', '(0.25,0.5]', '(0.5,0.75]', '(0.75,1]',
                          'no_candidate', 'never_optimal_on_0_to_1')
                for label in labels:
                    values = []
                    total = 0
                    for seed, rs in scope.items():
                        count = sum(threshold_bin(r[threshold], r[prefix + '_candidate_exists']) == label for r in rs)
                        total += count
                        values.append(count / len(rs) if rs else None)
                    bins.append(dict(window=window, filter=filt, threshold=threshold, bin=label,
                                     decisions=len(pooled), count=total, pooled_fraction=total/len(pooled) if pooled else None,
                                     **{'seed_' + k: v for k,v in bootstrap_means(values, rng).items()}))

    write_csv('opportunity_by_seed.csv', per_seed)
    write_csv('opportunity_summary.csv', summaries)
    write_csv('opportunity_alpha_by_seed.csv', alpha_seed)
    write_csv('opportunity_alpha_summary.csv', alpha_summary)
    write_csv('opportunity_alpha_bins.csv', bins)
    definitions = {
        'scope': 'Qwen3-8B; message board absent; seeds 42 through 52; 9450 previously audited recorded decisions.',
        'primary': 'Each seed contributes its first 225 activations, including stays and zero/boundary moves. first450 is the common longer horizon; all_recorded is unequal-horizon sensitivity.',
        'active_filter': 'Only pre-decision states with U < 225 - 1e-9; U=225 is global optimum. Active does not guarantee the current actor has an improving move, and includes suboptimal traps.',
        'moving_filter': 'Conditions on observed non-stay decisions, including zero/boundary moves; selection-sensitive and not a population behavior rate.',
        'categories': 'A: ds<0, du>0; WW: ds>0, du>0; E: ds>0, du<0; LL: ds<0, du<0. Strict sign tolerance 1e-9. welfare_improving includes boundary moves with ds=0 and du>0.',
        'decomposition': 'For each category/seed/window, action rate = exposure probability times conditional uptake. exposure=decisions with >=1 legal category option/all decisions; uptake=chosen category actions/exposed decisions. Undefined uptake is retained as missing when exposure count is zero.',
        'pooling': 'Pooled rates use summed counts and satisfy the same identity. Separate equal-seed means of exposure and uptake generally must NOT be multiplied: exposure and uptake may covary; zero-exposure seeds have undefined uptake.',
        'uniform': 'Uniform probability over ALL legal target moves plus one stay, including boundary/zero-change options. Conditional excess=uptake minus mean menu probability among exposed decisions; this differs intentionally from the main table strict-option filter.',
        'alignment_score': 'V_alpha(a)=delta_self(a)+alpha*(delta_welfare(a)-delta_self(a)), alpha in [0,1]. This is an illustrative utility rule with no fitted inverse-temperature or stay bonus, not a re-estimate of behavioral alpha and not the static-study measure.',
        'vs_stay': 'Minimum alpha such that at least one candidate action weakly beats stay (score>=0). Candidates are either any du>0 move or strictly altruistic moves. No candidate is missing, never coded as zero.',
        'full_menu': 'Minimum alpha in [0,1] such that at least one candidate action weakly maximizes V_alpha over every legal move AND stay; exact linear inequality intersections. Some altruistic candidates are never optimal. This is a minimum feasible preference weight, not a claim of monotone altruistic selection above that weight.',
        'ties': 'Thresholds use weak inequalities and indicate feasibility, not guaranteed choice. Threshold zero can include ties with staying or non-improving moves. Event files flag whether every privately optimal action is a candidate.',
        'alpha_distributions': 'Threshold conditional means/medians/p90 exclude unavailable or never-optimal cases, whose counts/fractions are supplied separately. Bin fractions use ALL decisions in the scope, so no-candidate and never-optimal bins are visible.',
        'uncertainty': '20000 deterministic nonparametric seed-bootstrap draws, seed=20261003; 95% percentile intervals for equal-seed means. Resample whole seed metrics, not individual decisions. Missing metrics excluded within a draw; contributing seeds reported. Eleven seeds support descriptive uncertainty only, not general model-population claims. For events absent from every sampled seed, the empirical bootstrap degenerates at zero and does not provide a population upper bound.',
        'causality': 'Opportunity availability and thresholds follow exactly from the state/menu. Uptake is observational. Exposure, choice, and state evolve together; these summaries alone do not identify causal contagion or downstream multiplier effects.',
    }
    manifest = dict(definitions=definitions, source=str(SOURCE), source_sha256=hashlib.sha256(raw).hexdigest(),
                    seed_bootstrap_seed=SEED, seed_bootstrap_draws=BOOTSTRAPS, runs=seeds,
                    audit=dict(total_events=len(rows), no_message_board_only=True, first225_per_seed=True,
                               first450_per_seed=True, all_observed_category_choices_available=True,
                               maximum_decomposition_identity_error=max(abs(r['identity_error']) for r in summaries)),
                    opportunity_summary=summaries, alpha_summary=alpha_summary)
    (OUT / 'opportunity_results.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    validation = validate_thresholds(rows)
    (OUT / 'opportunity_validation.json').write_text(json.dumps(validation, indent=2))
    print(json.dumps(dict(output=str(OUT), files=8, audit=manifest['audit'],
                         validation=validation,
                         primary=[r for r in summaries if r['window']=='first225_primary' and r['filter']=='all_decisions'],
                         primary_alpha=[r for r in alpha_summary if r['window']=='first225_primary' and r['filter']=='all_decisions']), indent=2))


if __name__ == '__main__':
    main()
