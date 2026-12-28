"""Add welfare recovery R without changing choice statistics or model groups.

The input 'poa' is the existing observed-welfare / social-optimum ratio.
Grauwin et al. (2009), Table 1, provides the asymptotic selfish reference
s = 1 / (1 + sqrt(1/3)) at m=0.5, alpha=0, T->0. This is not a worst-Nash bound.
"""
import math
import statistics

SELFISH_EFFICIENCY = 1 / (1 + math.sqrt(1 / 3))
KEY = 'welfare_recovery'


def recovery(efficiency):
    """Zero at the selfish reference and one at the ideal; do not clip negatives."""
    return (efficiency - SELFISH_EFFICIENCY) / (1 - SELFISH_EFFICIENCY)


def recovery_moments(poa):
    return dict(n=poa['n'],
                mean=recovery(poa['mean']) if poa['mean'] is not None else None,
                sd=poa['sd'] / (1 - SELFISH_EFFICIENCY) if poa['sd'] is not None else None)


def attach_welfare_recovery(payload):
    """Transform run values and existing aggregates, preserving replication units.

    In particular, the MARL SD remains across trained policies, each already
    averaging its evaluation cases. An affine transform commutes with both
    levels of that aggregation. No independent evaluation count is invented.
    """
    for run in payload['runs']:
        run['macro'][KEY] = recovery(run['macro']['poa'])
    for row in payload.get('report_only_rows', []):
        row['macro'][KEY] = recovery_moments(row['macro']['poa'])
    for row in payload['summary']:
        row['macro'][KEY] = recovery_moments(row['macro']['poa'])
        selected = [r['macro'][KEY] for r in payload['runs']
                    if r['model'] == row['model'] and r['condition'] == row['condition']]
        if selected:
            assert len(selected) == row['n']
            assert math.isclose(statistics.mean(selected), row['macro'][KEY]['mean'], abs_tol=1e-12)
            if len(selected) > 1:
                assert math.isclose(statistics.stdev(selected), row['macro'][KEY]['sd'], abs_tol=1e-12)
            else:
                assert row['macro'][KEY]['sd'] is None
    payload['welfare_recovery_specification'] = dict(
        symbol='R', field=KEY,
        formula='(eta-s)/(1-s)', eta='existing PoA: U_observed/U_ideal',
        selfish_normalized_welfare=SELFISH_EFFICIENCY,
        source='Grauwin et al. (2009), Table 1, DOI: 10.1073/pnas.0906263106',
        reference_parameters=dict(m=0.5, alpha=0, temperature='T->0', size='large-system limit'),
        interpretation='R=0 matches the selfish reference; R=1 reaches the ideal; negatives are retained.',
        uncertainty='SD_R=SD_eta/(1-s); same replication units as PoA; baseline approximation uncertainty excluded.',
        comparison_scope='Common normalized reference for all rows, including Human/MARL; not an exact finite-system prediction.',
        human_note='Use each session\'s existing exact-optimum normalization, including the 98-person session; common s is an approximate reference.',
        behavior_note='Affine welfare rescaling; does not identify altruistic motives or change group labels.'
    )

