"""Refit the main GSD1 choices after removing the upper bound on alpha.

Run from the workspace with
    python Code_modification/social_choice_export/alpha_upper_bound_sensitivity.py

The saved main fits are read-only inputs. The likelihood, first-round window,
full feasible menus, beta bounds, and stay-intercept bounds are preserved.
Only the constraint theta_others <= theta_self is removed. Comparing the
optimum with theta_self=0 checks whether a finite coefficient ratio can be
resolved at the stated numerical likelihood tolerance.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import threading
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

HERE = Path(__file__).resolve().parent
ESTIMATOR = HERE.parent / 'alpha_calculation_code'
sys.path.insert(0, str(ESTIMATOR / 'outputs'))
sys.path.insert(0, str(ESTIMATOR / 'work'))
from candidate_events import event
from fit_alpha import design
from fit_fixed_beta import linear_objective


def read_archive_mapping(archive):
    mapping = {}
    manifest = json.loads(archive.read('manifest/source_mapping.json'))
    for item in manifest['files']:
        path = item['logical_path']
        if path.startswith('data/gsd1/data/') and '/trajectories/' in path and path.endswith('.json'):
            previous = mapping.get(path)
            if previous and previous['sha256'] != item['sha256']:
                raise ValueError(f'Conflicting archive mapping for {path}')
            mapping[path] = item
    runs = defaultdict(list)
    for path, item in mapping.items():
        runs[path.split('/trajectories/')[0]].append((path, item))
    return runs


def read_events(record, root, archive, archive_runs, archive_lock):
    digest = hashlib.sha256()
    trajectories = []
    board = 'with_bbs' if record['condition'] == 'Present' else 'no_bbs'
    prefix = f"data/gsd1/data/seed{record['seed']}/{record['model_key']}/{board}_var0.7"
    if archive is not None:
        files = sorted(archive_runs[prefix], key=lambda pair: pair[0].split('/')[-1])
        if len(files) != record['fit']['n_decisions']:
            raise ValueError(f'Incomplete archive trajectories for {prefix}')
        # Older Python ZipFile readers share a seek position across threads.
        # Serialize reads while menu reconstruction and fitting run in parallel.
        with archive_lock:
            payloads = [archive.read(item['stored_path']) for _, item in files]
        for (path, item), payload in zip(files, payloads):
            if hashlib.sha256(payload).hexdigest() != item['sha256']:
                raise ValueError(f'Archive payload hash mismatch for {path}')
        source_kind = 'source-mapped archive'
    else:
        path = root / record['source'] / 'trajectories'
        files = sorted(path.glob('R*.json'))
        if len(files) != record['fit']['n_decisions']:
            raise ValueError(f'Incomplete native trajectories at {path}; use --archive')
        payloads = [path.read_bytes() for path in files]
        prefix = record['source']
        source_kind = 'native run folder'
    for payload in payloads:
        trajectory = json.loads(payload.decode('utf-8-sig'))
        digest.update(json.dumps(trajectory, sort_keys=True).encode())
        trajectories.append(trajectory)
    if digest.hexdigest() != record['trajectory_sha256']:
        raise ValueError(f'Trajectory fingerprint differs from the main fit for {prefix}')
    first = min(h['step'] for t in trajectories for h in t['migration_history'])
    events = [event(h, t['agent_profile']['agent_id']) for t in trajectories
              for h in t['migration_history'] if h['step'] == first]
    expected = record['fit']['n_decisions']
    if len(events) != expected or len({e['agent_id'] for e in events}) != expected:
        raise ValueError(f'Incomplete first-round choices for {prefix}')
    return events, source_kind, prefix


def optimize(objective, initial, lower, upper, constraints=()):
    """Use the existing convex likelihood with two numerical optimizers."""
    bounds = Bounds(lower, upper)
    method = 'SLSQP' if constraints else 'L-BFGS-B'
    options = {'maxiter': 5000, 'ftol': 1e-13}
    if not constraints:
        options.update(ftol=1e-15, gtol=1e-10, maxls=100)
    first = minimize(objective, initial, jac=True, method=method, bounds=bounds,
                     constraints=constraints, options=options)
    check = minimize(objective, first.x, jac=True, method='SLSQP', bounds=bounds,
                     constraints=constraints, options={'maxiter': 5000, 'ftol': 1e-13})
    return min((first, check), key=lambda result: result.fun)


def projected_gradient(theta, gradient, lower, upper):
    residual = gradient.copy()
    for index in range(len(theta)):
        if theta[index] <= lower[index] + 1e-7:
            residual[index] = min(gradient[index], 0.)
        if theta[index] >= upper[index] - 1e-7:
            residual[index] = max(gradient[index], 0.)
    return float(np.max(np.abs(residual)))


def fixed_alpha_profile(evaluate, alpha, initial, n):
    # Parameterize using the others coefficient, keeping its scale stable as
    # alpha grows. At infinity, the own coefficient is fixed to zero.
    inverse = 0. if alpha is None else 1. / alpha

    def objective(point):
        others, stay = point
        loss, gradient = evaluate([inverse * others, others, stay])
        return loss, np.array([inverse * gradient[0] + gradient[1], gradient[2]])

    upper = np.inf if alpha is None else 10000. * alpha
    fitted = optimize(objective, initial, [0., -30.], [upper, 30.])
    residual = projected_gradient(fitted.x, objective(fitted.x)[1], [0., -30.], [upper, 30.])
    if residual > 1e-6:
        raise ValueError(f'Unresolved fixed-alpha profile at {alpha}: KKT={residual}')
    others, stay = map(float, fitted.x)
    return dict(fixed_alpha=alpha, own_coefficient=inverse * others,
                others_coefficient=others, stay_intercept=stay,
                negative_log_likelihood=float(fitted.fun * n),
                optimizer_success=bool(fitted.success), kkt_error=residual)


def fit_run(record, root, archive, archive_runs, archive_lock, identification_tolerance):
    events, source_kind, source = read_events(record, root, archive, archive_runs, archive_lock)
    features, valid, selected = design(events)
    n = len(events)

    def evaluate(theta):
        loss, gradient = linear_objective(theta, features, valid, selected)
        return loss / n, gradient / n

    saved = record['fit']
    initial = [saved['beta'], saved['beta'] * saved['alpha'], saved['gamma_stay']]
    evaluated_nll = evaluate(initial)[0] * n
    if abs(evaluated_nll - saved['negative_log_likelihood']) > 1e-4:
        raise ValueError(f'Saved likelihood does not match the source menus for {source}')
    lower = np.array([0., 0., -30.])
    upper = np.array([10000., np.inf, 30.])
    restriction = [LinearConstraint([1., -1., 0.], 0., np.inf)]
    bounded = optimize(evaluate, initial, lower, [10000., 10000., 30.], restriction)
    if abs(bounded.fun * n - saved['negative_log_likelihood']) > 1e-4:
        raise ValueError(f'Bounded likelihood does not reproduce the main fit for {source}')
    unrestricted = optimize(evaluate, bounded.x, lower, upper)
    own, others, stay = map(float, unrestricted.x)
    loss, gradient = evaluate(unrestricted.x)
    limit = fixed_alpha_profile(evaluate, None, [others, stay], n)
    if limit['negative_log_likelihood'] < loss * n - 1e-7:
        limit_theta = [0., limit['others_coefficient'], limit['stay_intercept']]
        unrestricted = optimize(evaluate, limit_theta, lower, upper)
        own, others, stay = map(float, unrestricted.x)
        loss, gradient = evaluate(unrestricted.x)
    kkt = projected_gradient(unrestricted.x, gradient, lower, upper)
    if kkt > 1e-6:
        raise ValueError(f'Unresolved uncapped optimum for {source}: KKT={kkt}')
    limit_gap = limit['negative_log_likelihood'] - loss * n
    if limit_gap < -1e-6:
        raise ValueError(f'Unrestricted optimum is worse than its zero-own profile for {source}')
    weak = limit_gap <= identification_tolerance or own <= 1e-8
    alpha = others / own if own > 1e-8 else None
    reported_alpha = None if weak else alpha
    flags = []
    if weak:
        flags.append('no reliably identified finite alpha')
    if own >= 10000. - 1e-5:
        flags.append('own coefficient at upper bound')
    if others <= 1e-7:
        flags.append('others coefficient at lower bound')
    if abs(stay) >= 30. - 1e-5:
        flags.append('stay intercept at bound')
    rank = int(np.linalg.matrix_rank((features - features[:, :1, :])[valid]))
    if rank < 3:
        flags.append('rank deficient design')
    cap_hit = saved['alpha'] >= 1. - 1e-5
    best_nll = min(loss * n, limit['negative_log_likelihood'])
    if best_nll > bounded.fun * n + 1e-6:
        raise ValueError(f'Uncapped fit is worse than its nested bounded fit for {source}')
    profiles = []
    if cap_hit or weak:
        for fixed in (1., 2., 5., 10., 100., 1000., None):
            profile = fixed_alpha_profile(evaluate, fixed, [others, stay], n)
            profile.update(model=record['model'], model_key=record['model_key'],
                           seed=record['seed'], condition=record['condition'])
            profiles.append(profile)
        if min(profile['negative_log_likelihood'] for profile in profiles) < best_nll - 1e-6:
            raise ValueError(f'Unrestricted optimum is worse than a feasible fixed-alpha profile for {source}')
    row = dict(
        model=record['model'], model_key=record['model_key'], seed=record['seed'],
        condition=record['condition'], n_decisions=n, source_kind=source_kind, source=source,
        trajectory_digest_matches=True, design_rank=rank,
        saved_alpha=saved['alpha'], saved_beta=saved['beta'], saved_gamma=saved['gamma_stay'],
        saved_nll=saved['negative_log_likelihood'], evaluated_saved_nll=evaluated_nll,
        saved_nll_gap=evaluated_nll - saved['negative_log_likelihood'],
        bounded_alpha=float(bounded.x[1] / bounded.x[0]), bounded_beta=float(bounded.x[0]),
        bounded_gamma=float(bounded.x[2]), bounded_nll=float(bounded.fun * n),
        bounded_optimizer_success=bool(bounded.success),
        unbounded_alpha=reported_alpha, optimizer_returned_alpha=alpha,
        unbounded_own_coefficient=own, unbounded_others_coefficient=others,
        unbounded_stay_intercept=stay, unbounded_nll=float(best_nll),
        unbounded_optimizer_nll=float(loss * n), unbounded_kkt_error=kkt,
        unbounded_optimizer_success=bool(unrestricted.success),
        zero_own_limit_nll=limit['negative_log_likelihood'], zero_own_limit_nll_gap=limit_gap,
        zero_own_limit_others_coefficient=limit['others_coefficient'],
        zero_own_limit_stay_intercept=limit['stay_intercept'],
        zero_own_limit_kkt_error=limit['kkt_error'],
        original_alpha_cap_hit=cap_hit, finite_alpha_identified=not weak,
        alpha_reporting_status='no reliably identified finite alpha' if weak else 'finite numerical optimum',
        nll_improvement=max(0., float(bounded.fun * n - best_nll)), flags='; '.join(flags))
    return row, profiles


def summary(rows, input_path, archive_path, tolerance):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model_key'], row['condition'])].append(row)
    models = []
    for (model, condition), group in sorted(groups.items()):
        old = [row['saved_alpha'] for row in group]
        new = [row['unbounded_alpha'] for row in group if row['unbounded_alpha'] is not None]
        complete = len(new) == len(old)
        models.append(dict(
            model=group[0]['model'], model_key=model, condition=condition, n_runs=len(group),
            bounded_alpha_mean=statistics.mean(old), bounded_alpha_sd=statistics.stdev(old),
            unbounded_alpha_mean=statistics.mean(new) if complete else None,
            unbounded_alpha_sd=statistics.stdev(new) if complete else None,
            unbounded_finite_runs=len(new), original_cap_hits=sum(r['original_alpha_cap_hit'] for r in group),
            weak_alpha_runs=len(old) - len(new),
            nll_improvement=sum(r['nll_improvement'] for r in group)))
    no_board = [row for row in models if row['condition'] == 'Absent']
    old_order = sorted(no_board, key=lambda row: -row['bounded_alpha_mean'])
    complete_no_board = all(row['unbounded_alpha_mean'] is not None for row in no_board)
    new_order = sorted(no_board, key=lambda row: -row['unbounded_alpha_mean']) if complete_no_board else []
    new_rank = {row['model_key']: rank for rank, row in enumerate(new_order, 1)}
    ranking = [dict(model=row['model'], model_key=row['model_key'], bounded_rank=rank,
                    unbounded_rank=new_rank.get(row['model_key'])) for rank, row in enumerate(old_order, 1)]
    return dict(
        schema_version=1, input_records=str(input_path), source_archive=str(archive_path) if archive_path else None,
        score='beta * delta_self + theta_others * (delta_system - delta_self) + gamma * is_stay',
        constraints=dict(own_coefficient=[0, 10000], others_coefficient=[0, None], stay_intercept=[-30, 30]),
        weak_identification=dict(
            criterion='Best total NLL with own coefficient fixed to zero differs from the unrestricted numerical optimum by at most the stated tolerance, or the fitted own coefficient is numerically zero.',
            total_nll_tolerance=tolerance,
            interpretation='Numerical finite-ratio identification check. This is not a calibrated confidence interval. A missing run alpha also leaves its complete-model mean and SD unavailable.'),
        n_runs=len(rows), n_decisions=sum(row['n_decisions'] for row in rows),
        original_cap_hits=sum(row['original_alpha_cap_hit'] for row in rows),
        unbounded_finite_runs=sum(row['finite_alpha_identified'] for row in rows),
        max_saved_nll_gap=max(abs(row['saved_nll_gap']) for row in rows),
        max_unbounded_kkt_error=max(row['unbounded_kkt_error'] for row in rows),
        nll_improvement=sum(row['nll_improvement'] for row in rows),
        weak_runs=[dict(model=row['model'], model_key=row['model_key'], seed=row['seed'], condition=row['condition'],
                        status=row['alpha_reporting_status']) for row in rows if not row['finite_alpha_identified']],
        model_summary=models, no_board_rank=ranking,
        no_board_rank_unchanged=all(row['bounded_rank'] == row['unbounded_rank'] for row in ranking)
        if complete_no_board else None)


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', type=Path, default=HERE.parents[1])
    parser.add_argument('--fit-records', type=Path, default=HERE.parent / 'results/alpha_results.json',
                        help='Complete main-cohort fit records: ten models, two conditions, seeds 42–51.')
    parser.add_argument('--archive', type=Path, help='Source-mapped GSD0_GSD1.zip. Defaults to the workspace archive when present.')
    parser.add_argument('--native-folders', action='store_true', help='Read the source run folders instead of the archive.')
    parser.add_argument('--output-dir', type=Path, default=HERE.parent / 'results')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--identification-nll-tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    if args.workers < 1 or args.identification_nll_tolerance <= 0:
        parser.error('Workers and the identification tolerance must be positive.')
    root = args.project_root.resolve()
    fits = json.loads(args.fit_records.read_text())
    records = fits['runs']
    cells = defaultdict(set)
    for record in records:
        cells[(record['model_key'], record['condition'])].add(record['seed'])
    if (len(records) != 200 or len(cells) != 20
            or {condition for _, condition in cells} != {'Absent', 'Present'}
            or len({model for model, _ in cells}) != 10
            or any(seeds != set(range(42, 52)) for seeds in cells.values())):
        raise ValueError('--fit-records requires the complete 200-run main cohort.')
    expected = 'softmax(beta * (delta_self + alpha * delta_others) + gamma * is_stay)'
    if fits['specification']['model'] != expected:
        raise ValueError('The input main-fit likelihood specification has changed.')
    archive_path = args.archive
    if archive_path is None and not args.native_folders:
        candidate = root / 'zihong/GSD0_GSD1.zip'
        archive_path = candidate if candidate.is_file() else None
    if args.native_folders and archive_path is not None:
        parser.error('--native-folders and --archive select different sources.')
    archive = zipfile.ZipFile(archive_path) if archive_path else None
    archive_lock = threading.Lock()
    try:
        mapping = read_archive_mapping(archive) if archive else None
        rows, profiles = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fit_run, record, root, archive, mapping, archive_lock,
                                   args.identification_nll_tolerance) for record in records]
            for future in as_completed(futures):
                row, fixed_profiles = future.result()
                rows.append(row)
                profiles.extend(fixed_profiles)
                if len(rows) % 20 == 0 or len(rows) == len(records):
                    print(f'Checked {len(rows)}/{len(records)} main fits', flush=True)
    finally:
        if archive is not None:
            archive.close()
    rows.sort(key=lambda row: (row['model_key'], row['condition'], row['seed']))
    profiles.sort(key=lambda row: (row['model_key'], row['condition'], row['seed'], row['fixed_alpha'] or np.inf))
    input_path = args.fit_records.resolve()
    if root in input_path.parents:
        input_path = input_path.relative_to(root)
    recorded_archive = archive_path.resolve() if archive_path else None
    if recorded_archive is not None and root in recorded_archive.parents:
        recorded_archive = recorded_archive.relative_to(root)
    result = summary(rows, input_path, recorded_archive, args.identification_nll_tolerance)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / 'alpha_upper_bound_sensitivity'
    write_csv(stem.with_suffix('.csv'), rows)
    if profiles:
        write_csv(args.output_dir / f'{stem.name}_profiles.csv', profiles)
    (args.output_dir / f'{stem.name}_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Saved {len(rows)} run audits and the sensitivity summary in {args.output_dir}')


if __name__ == '__main__':
    main()
