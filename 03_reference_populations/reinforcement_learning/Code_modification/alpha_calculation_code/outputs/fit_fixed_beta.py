"""Restricted likelihood fit: beta is fixed; alpha and stay intercept are fitted.

Utilities retain the original units. The default beta=1 is a sensitivity test,
not a replacement for the original jointly estimated model.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from fit_alpha import design, fit


def linear_objective(theta, x, valid, y):
    scores = np.where(valid, x @ theta, -np.inf)
    normalizer = logsumexp(scores, axis=1)
    residual = np.exp(scores - normalizer[:, None])
    residual[np.arange(len(y)), y] -= 1
    loss = np.sum(normalizer - scores[np.arange(len(y)), y])
    gradient = np.einsum('nk,nkj->j', residual, x)
    return float(loss), gradient


def contrast_rank(x, valid, columns):
    contrasts = (x - x[:, :1, :])[valid]
    return int(np.linalg.matrix_rank(contrasts[:, columns]))


def fit_fixed_beta(events, beta=1.0, upper=1.0):
    if not events:
        raise ValueError('At least one decision is required')
    if not np.isfinite(beta) or beta <= 0 or upper <= 0:
        raise ValueError('Fixed beta and alpha upper bound must be positive')
    x, valid, y = design(events)

    def objective(q):
        loss, gradient = linear_objective([beta, beta*q[0], q[1]], x, valid, y)
        return loss, gradient[[1, 2]] * [beta, 1]

    fits = [minimize(objective, [a, 0], jac=True, method='L-BFGS-B',
                     bounds=[(0, upper), (-30, 30)],
                     options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-7})
            for a in (0, upper/2, upper)]
    best = min(fits, key=lambda result: result.fun)
    if not best.success:
        check = minimize(objective, best.x, jac=True, method='SLSQP',
                         bounds=[(0, upper), (-30, 30)],
                         options={'maxiter': 1000, 'ftol': 1e-10})
        if check.success and check.fun <= best.fun + 1e-7:
            best = check
    alpha, gamma = best.x
    rank = contrast_rank(x, valid, [1, 2])
    identified = rank == 2
    scores = np.where(valid, x @ [beta, beta*alpha, gamma], -np.inf)
    return {
        'n_decisions': len(events),
        'n_stays': int(sum(e['from_block'] == e['to_block'] for e in events)),
        'alpha': float(alpha) if identified and best.success else None,
        'alpha_optimizer_value': float(alpha),
        'beta': float(beta), 'beta_fixed': True, 'gamma_stay': float(gamma),
        'negative_log_likelihood': float(best.fun),
        'mean_log_loss': float(best.fun / len(events)),
        'in_sample_top1_accuracy': float(np.mean(scores.argmax(axis=1) == y)),
        'optimizer_success': bool(best.success),
        'optimizer_message': str(best.message),
        'contrast_rank': rank, 'identified': identified,
        'alpha_on_boundary': bool(alpha < 1e-5 or alpha > upper-1e-5),
        'nuisance_on_boundary': bool(abs(gamma) > 29.99),
        'alpha_allowed_range': [0, upper],
        'all_candidates_and_stays_included': True,
        'status': ('optimizer_failed' if not best.success else 'rank_deficient'
                   if not identified else 'boundary' if alpha < 1e-5 or alpha > upper-1e-5
                   else 'interior'),
    }


def compare_fits(events, beta=1.0):
    """Fit both models to exactly the same events; check the nested likelihood."""
    restricted = fit_fixed_beta(events, beta=beta)
    unrestricted = fit(events, profile=False)
    x, valid, y = design(events)
    # Independent convex parameterization, as in the supplied finalization stage.
    # theta=(beta, beta*alpha, gamma), with 0 <= theta_others <= theta_self.
    q = [unrestricted['beta'], unrestricted['beta']*unrestricted['alpha'],
         unrestricted['gamma_stay']]
    check = minimize(lambda theta: linear_objective(theta, x, valid, y), q,
                     jac=True, method='SLSQP',
                     bounds=[(0, 10000), (0, 10000), (-30, 30)],
                     constraints=[{'type': 'ineq', 'fun': lambda t: t[0]-t[1],
                                   'jac': lambda t: np.array([1., -1., 0.])}],
                     options={'maxiter': 1000, 'ftol': 1e-9})
    unrestricted['independent_check_success'] = bool(check.success)
    unrestricted['independent_nll_difference'] = float(check.fun-unrestricted['negative_log_likelihood'])
    if check.success and (not unrestricted['optimizer_success'] or
                          check.fun < unrestricted['negative_log_likelihood']-1e-7):
        b, other, gamma = check.x
        alpha = other/b if b > 1e-6 else 0.0
        scores = np.where(valid, x @ check.x, -np.inf)
        unrestricted.update(alpha=float(alpha), beta=float(b), gamma_stay=float(gamma),
                            negative_log_likelihood=float(check.fun),
                            mean_log_loss=float(check.fun/len(events)), optimizer_success=True,
                            in_sample_top1_accuracy=float(np.mean(scores.argmax(axis=1) == y)),
                            alpha_on_boundary=bool(alpha < 1e-5 or alpha > 1-1e-5),
                            nuisance_on_boundary=bool(b > 9999 or abs(gamma) > 29.99),
                            optimizer_resolution='Independent convex SLSQP fit')
    rank = contrast_rank(x, valid, [0, 1, 2])
    identified = rank == 3 and unrestricted['beta'] >= 1e-6
    unrestricted.update(contrast_rank=rank, identified=identified, beta_fixed=False)
    if not identified or not unrestricted['optimizer_success']:
        unrestricted['alpha_optimizer_value'] = unrestricted['alpha']
        unrestricted['alpha'] = None
    gap = restricted['negative_log_likelihood']-unrestricted['negative_log_likelihood']
    if gap < -1e-5:
        raise RuntimeError(f'Free-beta fit is worse than its nested beta={beta} fit: {gap}')
    return {'free_beta': unrestricted, 'fixed_beta': restricted,
            'fixed_minus_free_mean_log_loss': float(gap/len(events))}
