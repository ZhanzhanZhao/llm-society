"""Reconstruct Yilin's recovery and strict-menu sacrifice bias from recorded choices."""

import json
from dataclasses import dataclass
from math import sqrt
from typing import Optional


SELFISH_REFERENCE = 1 / (1 + sqrt(1 / 3))


@dataclass(frozen=True)
class RunMeasures:
    recovery: float
    sacrifice_bias: Optional[float]
    opportunities: int
    refilled: int
    empty_events: int
    costly_entries: int
    final: tuple


def _utility_numerators(capacity):
    # Multiply the piecewise linear utility by 2H, so ties on either delta
    # remain exact even for the 22-slot blocks.
    return [min(4 * k, 3 * capacity - 2 * k) for k in range(capacity + 1)]


def recovery_from_occupancies(occupancies, capacity, population):
    if (len(occupancies) != 9 or 2 * population != 9 * capacity or
            sum(occupancies) != population or any(k < 0 or k > capacity for k in occupancies)):
        raise ValueError(f"Invalid final block populations: {occupancies}")
    utility = _utility_numerators(capacity)
    efficiency = sum(k * utility[k] for k in occupancies) / (2 * capacity * population)
    return (efficiency - SELFISH_REFERENCE) / (1 - SELFISH_REFERENCE)


def _sacrifice_choice(occupancies, source, destination, capacity, utility, total):
    """Return (chosen, chance) for an eligible menu, otherwise None."""
    original = occupancies[source]
    departure = total[original - 1] - total[original]
    strict_count = sacrifices = 0
    valid_choice = destination == source
    chose_sacrifice = False
    for block, k in enumerate(occupancies):
        if block == source or k == capacity:
            continue
        own_change = utility[k + 1] - utility[original]
        group_change = departure + total[k + 1] - total[k]
        if own_change == 0 or group_change == 0:
            continue
        strict_count += 1
        sacrifice = own_change < 0 and group_change > 0
        sacrifices += sacrifice
        if block == destination:
            valid_choice = True
            chose_sacrifice = sacrifice
    if valid_choice and sacrifices:
        return chose_sacrifice, sacrifices / (strict_count + 1)
    return None


def replay_run(archive, run_path, population):
    """Reconstruct recovery, sacrifice bias and vacancy transitions for one run.

    Mirrors paper_metrics.py::analyze using the ordered step_log. Validate
    the recorded move against its two states and track continuity between turns.
    """
    rounds = json.loads(archive.read(f"{run_path}/step_log.json"))
    state = json.loads(archive.read(f"{run_path}/simulation_state.json"))
    if not rounds or state.get("n_failed_decisions") or rounds[-1]["step"] != state["last_completed_step"]:
        raise ValueError(f"Incomplete run: {run_path}")

    first = rounds[0]["actions"][0]["density_before"]
    blocks = len(first)
    capacity, remainder = divmod(2 * population, blocks)
    if remainder or capacity < 1:
        raise ValueError(f"Invalid block capacity: {run_path}")
    utility = _utility_numerators(capacity)
    total = [k * v for k, v in enumerate(utility)]
    occupancies = [round(density * capacity) for density in first]
    # Densities in the log are rounded to four decimal places. At these
    # capacities each stored density represents exactly one occupancy.
    densities = [round(k / capacity, 4) for k in range(capacity + 1)]
    observed_densities = [densities[k] for k in occupancies]
    if len(set(densities)) != capacity + 1 or sum(occupancies) != population or min(occupancies) < 1:
        raise ValueError(f"Invalid initial occupancies: {run_path}")
    chosen = opportunities = 0
    refilled = empty_events = costly_entries = 0
    expected = 0.0
    for step, entry in enumerate(rounds):
        actions = entry["actions"]
        if entry["step"] != step or len(actions) != population:
            raise ValueError(f"Incomplete step {step}: {run_path}")
        for action in actions:
            source = int(action["from"].split()[0])
            destination = int(action["move"].split()[0])
            if action["density_before"] != observed_densities or occupancies[source] < 1:
                raise ValueError(f"Inconsistent pre-move state at step {step}: {run_path}")
            if source != destination and occupancies[destination] >= capacity:
                raise ValueError(f"Move into full block at step {step}: {run_path}")
            opportunity = _sacrifice_choice(occupancies, source, destination, capacity, utility, total)
            if opportunity is not None:
                observed, chance = opportunity
                chosen += observed
                expected += chance
                opportunities += 1

            if source != destination:
                # All nine blocks start occupied. Subsequent entries into an empty
                # block therefore refill a vacancy created earlier in the same run.
                refilled += occupancies[destination] == 0
                empty_events += occupancies[source] == 1
                destination_count = occupancies[destination]
                if 2 * destination_count < capacity:
                    costly_entries += utility[destination_count + 1] < utility[occupancies[source]]
            occupancies[source] -= 1
            occupancies[destination] += 1
            observed_densities[source] = densities[occupancies[source]]
            observed_densities[destination] = densities[occupancies[destination]]
            if action["density_after"] != observed_densities:
                raise ValueError(f"Inconsistent post-move state at step {step}: {run_path}")

    recovery = recovery_from_occupancies(occupancies, capacity, population)
    bias = 100 * (chosen - expected) / opportunities if opportunities else None
    return RunMeasures(recovery, bias, opportunities, refilled, empty_events,
                       costly_entries, tuple(occupancies))
