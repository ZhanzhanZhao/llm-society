"""Recalculate the matched first-round coefficients from archived action menus and choices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def convex_check(events):
    """Independently solve in own-utility, others-utility and stay coefficients."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    width = max(len(scene['menu']) for scene, _ in events)
    x = np.zeros((len(events), width, 3))
    valid = np.zeros((len(events), width), dtype=bool)
    chosen = []
    for i, (scene, target) in enumerate(events):
        for j, action in enumerate(scene['menu']):
            x[i, j] = (action['delta_self'], action['delta_others'], action['target'] == scene['origin'])
            valid[i, j] = True
            if action['target'] == target:
                chosen.append(j)
    indices = np.arange(len(events))

    def objective(theta):
        scores = np.where(valid, x @ theta, -np.inf)
        norms = logsumexp(scores, axis=1)
        residual = np.exp(scores - norms[:, None])
        residual[indices, chosen] -= 1
        return np.mean(norms - scores[indices, chosen]), np.einsum('ij,ijk->k', residual, x) / len(events)

    solutions = []
    for start in ([2., 1., 0.], [15., 2., 1.]):
        result = minimize(objective, start, jac=True, method='SLSQP',
                          bounds=[(0, 10000), (0, 10000), (-30, 30)],
                          constraints=[{'type': 'ineq', 'fun': lambda t: t[0] - t[1],
                                        'jac': lambda t: np.array([1., -1., 0.])}],
                          options={'ftol': 1e-13, 'maxiter': 3000})
        if not result.success or result.x[0] <= 1e-6:
            raise ValueError('Independent convex fit failed to identify alpha.')
        solutions.append((result.x[1] / result.x[0], result.fun * len(events)))
    if abs(solutions[0][1] - solutions[1][1]) > 1e-4:
        raise ValueError('Independent fits disagree in likelihood.')
    return min(solutions, key=lambda item: item[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='Original model identifier, for example glm-4.7')
    parser.add_argument('--seed', type=int, help='One of the ten seeds, 42–51')
    args = parser.parse_args()
    pairs = defaultdict(list)
    for line in (ROOT / 'matched/matched_decisions.jsonl').read_bytes().splitlines():
        pair = json.loads(line)
        if args.model and pair['model'] != args.model:
            continue
        if args.seed is not None and pair['seed'] != args.seed:
            continue
        pairs[pair['model'], pair['seed']].append(pair)
    if not pairs:
        parser.error('No matching records.')
    keep = {p['scene_id'] for group in pairs.values() for p in group}
    saved = {(r['model'], r['seed']): r for r in
             json.loads((ROOT / 'matched/run_results.json').read_bytes())}
    with TemporaryDirectory() as tmp, ZipFile(ROOT / 'catalogue_and_responses.zip') as archive:
        archive.extract('outputs/fit_pooled_alpha.py', tmp)
        sys.path.insert(0, str(Path(tmp) / 'outputs'))
        from fit_pooled_alpha import estimate
        scenes = {}
        with archive.open('outputs/all_scenes.jsonl') as records:
            for line in records:
                row = json.loads(line)
                if row['scene_id'] in keep:
                    scenes[row['scene_id']] = row
        print('model,seed,setting,matched_decisions,alpha,archived_alpha')
        for key, group in sorted(pairs.items()):
            for side in ('isolated', 'dynamic'):
                events = []
                for pair in group:
                    scene = scenes[pair['scene_id']]
                    assert scene['origin'] == pair['origin'] and scene['populations'] == pair['populations']
                    events.append((scene, pair[side + '_chosen']))
                fit = estimate(events, profile=False)
                reference = saved[key][side + '_fit']
                alpha, nll = fit['alpha'], fit['negative_log_likelihood']
                if alpha is None:
                    alpha, nll = convex_check(events)
                if abs(nll - reference['negative_log_likelihood']) > 1e-4:
                    raise ValueError(f'Likelihood outside tolerance: {key}, {side}')
                if abs(alpha - reference['alpha']) > 5e-4:
                    raise ValueError(f'Fitted coefficient outside tolerance: {key}, {side}')
                print(*key, side, len(events), alpha, reference['alpha'], sep=',')


if __name__ == '__main__':
    main()
