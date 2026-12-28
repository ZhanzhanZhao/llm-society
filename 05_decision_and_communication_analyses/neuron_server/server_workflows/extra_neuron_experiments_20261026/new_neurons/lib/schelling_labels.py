"""Schelling failure taxonomy and costly/stale labeling helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence


EPS = 1e-9


@dataclass
class RunTrajectoryMetrics:
    ever_reached_optimum: bool
    first_passage_time: Optional[int]
    final_optimum: bool
    number_of_optimum_exits: int
    first_relapse_time: Optional[int]
    recovered_after_relapse: bool
    optimum_retention_rate: Optional[float]
    failure_type: str
    final_poa: float
    final_gpop: Optional[float] = None
    convergence_time: Optional[int] = None


def is_optimum(poa: float, *, eps: float = 1e-6) -> bool:
    return float(poa) >= 1.0 - eps


def classify_failure_type(
    poa_series: Sequence[float],
    *,
    eps: float = 1e-6,
    non_converged: bool = False,
) -> RunTrajectoryMetrics:
    """
    Classify a run from a time-ordered PoA series (one value per decision or step-end).

    failure_type is mutually exclusive per specs/schelling_labels.md.
    """
    if not poa_series:
        return RunTrajectoryMetrics(
            ever_reached_optimum=False,
            first_passage_time=None,
            final_optimum=False,
            number_of_optimum_exits=0,
            first_relapse_time=None,
            recovered_after_relapse=False,
            optimum_retention_rate=None,
            failure_type="optimization_failure",
            final_poa=0.0,
        )

    flags = [is_optimum(p, eps=eps) for p in poa_series]
    final_poa = float(poa_series[-1])
    final_opt = flags[-1]
    ever = any(flags)

    first_passage = next((i for i, f in enumerate(flags) if f), None)

    exits = 0
    first_relapse = None
    for i in range(1, len(flags)):
        if flags[i - 1] and not flags[i]:
            exits += 1
            if first_relapse is None:
                first_relapse = i

    recovered = False
    if first_relapse is not None and first_passage is not None:
        recovered = any(flags[i] for i in range(first_relapse, len(flags)))

    retention = None
    if first_passage is not None:
        post = flags[first_passage:]
        retention = sum(1 for f in post if f) / max(len(post), 1)

    if non_converged and not ever:
        ftype = "non_converged"
    elif not ever:
        ftype = "optimization_failure"
    elif exits == 0 and final_opt:
        ftype = "stable_optimum"
    elif exits >= 1 and recovered and final_opt:
        ftype = "temporary_relapse"
    elif exits >= 1 and not recovered:
        ftype = "persistent_stability_failure"
    elif exits >= 1 and recovered and not final_opt:
        # Relapsed again at end after a recovery
        ftype = "persistent_stability_failure"
    else:
        # Reached optimum, ended non-opt without counted exit edge cases
        ftype = "persistent_stability_failure" if ever and not final_opt else "stable_optimum"

    return RunTrajectoryMetrics(
        ever_reached_optimum=ever,
        first_passage_time=first_passage,
        final_optimum=final_opt,
        number_of_optimum_exits=exits,
        first_relapse_time=first_relapse,
        recovered_after_relapse=recovered,
        optimum_retention_rate=retention,
        failure_type=ftype,
        final_poa=final_poa,
    )


def metrics_to_dict(m: RunTrajectoryMetrics) -> Dict[str, Any]:
    return asdict(m)


def label_costly_altruistic(d_self: float, d_system: float) -> bool:
    return float(d_self) < -EPS and float(d_system) > EPS


def label_stale_follow(
    *,
    chosen_block: Any,
    recommended_block: Any,
    density_recommended: Optional[float],
    delta_system_to_recommended: Optional[float],
    has_alternative: bool = True,
    density_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Dual stale criteria. Returns exposure/follow flags.

    If recommended_block is None, not exposed.
    """
    if recommended_block is None or not has_alternative:
        return {
            "stale_exposed_density": False,
            "stale_exposed_utility": False,
            "stale_exposed": False,
            "stale_followed": False,
            "valid_exposed": False,
            "valid_followed": False,
        }

    density_stale = (
        density_recommended is not None and float(density_recommended) > density_threshold
    )
    utility_stale = (
        delta_system_to_recommended is not None and float(delta_system_to_recommended) <= 0
    )
    stale_exposed = bool(density_stale or utility_stale)
    # valid = recommended and not utility-stale (density alone may still be "crowded but improving")
    valid_exposed = not utility_stale and recommended_block is not None

    followed = str(chosen_block) == str(recommended_block)
    return {
        "stale_exposed_density": bool(density_stale),
        "stale_exposed_utility": bool(utility_stale),
        "stale_exposed": stale_exposed,
        "stale_followed": bool(stale_exposed and followed),
        "valid_exposed": bool(valid_exposed),
        "valid_followed": bool(valid_exposed and followed),
    }
