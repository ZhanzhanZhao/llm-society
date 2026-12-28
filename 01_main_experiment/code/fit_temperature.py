"""PNAS-inspired G/T choice model with no stay intercept.

G = delta_self + alpha * delta_others, with 0 <= alpha <= 1.
All available actions, including stay, compete via softmax(G/T).
For a single proposed move versus stay this reduces to the PNAS logistic rule.
For numerical stability optimize theta=(1/T, alpha/T), a convex parameterization.
T is a behavioral temperature, not the LLM API sampling-temperature setting.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from fit_alpha import design
from fit_fixed_beta import linear_objective, contrast_rank


def choice_probabilities(events, alpha, temperature):
    if not 0 <= alpha <= 1 or temperature <= 0 or np.isnan(temperature):
        raise ValueError('Require alpha in [0,1] and positive temperature')
    x, valid, _ = design(events)
    scores = np.where(valid, (x[:, :, 0]+alpha*x[:, :, 1])/temperature, -np.inf)
    return np.exp(scores-logsumexp(scores, axis=1)[:, None])


def fit_temperature(events, max_inverse_temperature=10000):
    if not events or max_inverse_temperature <= 0:
        raise ValueError('Require decisions and a positive inverse-temperature bound')
    x, valid, y = design(events)

    def objective(q):
        loss, gradient = linear_objective([q[0], q[1], 0.0], x, valid, y)
        return loss, gradient[:2]

    constraint = {'type': 'ineq', 'fun': lambda q: q[0]-q[1],
                  'jac': lambda q: np.array([1., -1.])}
    starts = [[s, s*a] for s in (1., 10.) for a in (0., .5, 1.)]
    starts = [np.minimum(q, max_inverse_temperature) for q in starts]
    fits = [minimize(objective, q, jac=True, method='SLSQP',
                     bounds=[(0, max_inverse_temperature)]*2,
                     constraints=[constraint],
                     options={'maxiter': 2000, 'ftol': 1e-10}) for q in starts]
    eligible = [r for r in fits if r.success and r.x[0] >= r.x[1]-1e-7]
    best = min(eligible or fits, key=lambda result: result.fun)
    inverse_t, others_weight = best.x
    zero = inverse_t < 1e-6
    rank = contrast_rank(x, valid, [0, 1])
    identified = rank == 2 and not zero and bool(eligible)
    alpha = float(np.clip(others_weight/inverse_t, 0, 1)) if not zero else None
    temperature = float(1/inverse_t) if not zero else None
    scores = np.where(valid, x @ [inverse_t, others_weight, 0.], -np.inf)
    probabilities = np.exp(scores-logsumexp(scores, axis=1)[:, None])
    n_stays = int(sum(e['from_block'] == e['to_block'] for e in events))
    return {
        'alpha': alpha if identified else None,
        'temperature': temperature if identified else None,
        'temperature_infinite': bool(zero),
        'alpha_optimizer_value': alpha,
        'temperature_optimizer_value': temperature,
        'inverse_temperature_internal': float(inverse_t),
        'others_coefficient_internal': float(others_weight),
        'gamma_stay': 0.0, 'gamma_estimated': False,
        'n_decisions': len(events), 'n_stays': n_stays,
        'observed_stay_fraction': n_stays/len(events),
        'predicted_stay_fraction': float(np.mean(np.sum(probabilities*x[:, :, 2], axis=1))),
        'negative_log_likelihood': float(best.fun),
        'mean_log_loss': float(best.fun/len(events)),
        'in_sample_top1_accuracy': float(np.mean(scores.argmax(axis=1) == y)),
        'optimizer_success': bool(eligible), 'optimizer_message': str(best.message),
        'contrast_rank': rank, 'identified': identified,
        'alpha_on_boundary': bool(alpha is not None and (alpha < 1e-5 or alpha > 1-1e-5)),
        'temperature_at_lower_bound': bool(inverse_t > max_inverse_temperature-1e-4),
        'alpha_allowed_range': [0, 1],
        'temperature_lower_bound': 1/max_inverse_temperature,
        'status': ('optimizer_failed' if not eligible else 'rank_deficient' if rank < 2
                   else 'infinite_temperature_alpha_unidentified' if zero
                   else 'boundary' if alpha < 1e-5 or alpha > 1-1e-5 else 'interior'),
        'all_candidates_and_stays_included': True,
    }
