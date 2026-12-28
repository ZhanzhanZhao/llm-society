"""Fixed N=225, H=50, 3x3 city designs. Spatial pairs share a multiset.

Copied from the verified initial-distribution generator, including the seeded
dihedral transform. `original` is the balanced density-0.5 layout (`uniform`).
`must_move` keeps its verified population multiset. `dispersion` interpolates from four full blocks plus 25 toward an even
spread, and stops at 80 percent of that path. Nine blocks of 25 are the
collective optimum, and on that layout staying is best for every resident.
Do not describe either layout inside a prompt as a general law about sparse
blocks.
"""

import math
import random

KINDS = (
    "uniform",
    "original",
    "perturbed",
    "random",
    "single_center",
    "dual_center",
    "gradient",
    "checkerboard",
    "clustered",
    "permuted",
    "must_move",
    "dispersion",
)
_CONCENTRATED = [50, 50, 50, 50, 25, 0, 0, 0, 0]
_UNIFORM = [25] * 9
# 1.0 lands on nine blocks of 25, where staying is best for every resident.
_DISPERSION_REACH = 0.8


def _integer_populations(raw, total=225, cap=50):
    scaled = [float(value) for value in raw]
    if abs(sum(scaled) - total) > 1e-6:
        factor = total / sum(scaled)
        scaled = [value * factor for value in scaled]
    base = [min(cap, int(math.floor(value + 1e-9))) for value in scaled]
    leftover = total - sum(base)
    order = sorted(
        range(len(scaled)),
        key=lambda index: (scaled[index] - math.floor(scaled[index] + 1e-9), -index),
        reverse=True,
    )
    cursor = 0
    while leftover > 0:
        index = order[cursor % len(order)]
        if base[index] < cap:
            base[index] += 1
            leftover -= 1
        cursor += 1
        if cursor > len(order) * (cap + 1):
            raise ValueError("dispersion populations do not fit capacity")
    if sum(base) != total or any(count < 0 or count > cap for count in base):
        raise ValueError("dispersion populations are invalid")
    return base


def dispersion_multiset(gear, gears=5):
    """Canonical populations for one gear. Gear 0 is concentrated; the last gear still has a payoff gap."""
    gears = int(gears)
    gear = int(gear)
    if gears < 2 or not 0 <= gear < gears:
        raise ValueError("dispersion gear is outside the ladder")
    weight = _DISPERSION_REACH * gear / (gears - 1)
    raw = [
        (1 - weight) * concentrated + weight * uniform
        for concentrated, uniform in zip(_CONCENTRATED, _UNIFORM)
    ]
    return _integer_populations(raw)


def dispersion_ladder(gears=5):
    return [dispersion_multiset(gear, gears) for gear in range(int(gears))]


def _orient(result, rng):
    result = list(result)
    for _ in range(rng.randrange(4)):
        result = [result[(2 - column) * 3 + row] for row in range(3) for column in range(3)]
    if rng.randrange(2):
        result = [result[row * 3 + 2 - column] for row in range(3) for column in range(3)]
    return result


def populations(kind, seed, mean_density=0.5, contrast=0.3, gear=None, gears=5):
    if kind == "original":
        kind = "uniform"
    rng = random.Random(seed)
    if kind in ("clustered", "checkerboard") and (mean_density != 0.5 or contrast != 0.3):
        center = round(50 * mean_density)
        delta = round(50 * contrast)
        if not 0 <= center - delta <= center + delta <= 50:
            raise ValueError("Mean density and contrast exceed capacity")
        base = populations(kind, seed)
        return [center + (delta if n == 40 else -delta if n == 10 else 0) for n in base]
    if mean_density != 0.5 or contrast != 0.3:
        raise ValueError("Parameter ablations are defined for clustered/checkerboard layouts")
    if kind == "dispersion":
        if gear is None:
            raise ValueError("dispersion requires a gear")
        result = dispersion_multiset(gear, gears)
        if len(set(result)) > 1:
            result = _orient(result, rng)
        assert sum(result) == 225 and all(0 <= n <= 50 for n in result)
        return result
    templates = {
        "uniform": [25] * 9,
        "perturbed": [23, 24, 25, 26, 27, 23, 24, 26, 27],
        "single_center": [22, 22, 22, 22, 49, 22, 22, 22, 22],
        "dual_center": [18, 49, 18, 18, 19, 18, 18, 49, 18],
        "gradient": [10, 25, 40, 10, 25, 40, 10, 25, 40],
        "checkerboard": [40, 10, 40, 10, 25, 10, 40, 10, 40],
        "clustered": [40, 40, 40, 40, 25, 10, 10, 10, 10],
        "permuted": [40, 40, 40, 40, 25, 10, 10, 10, 10],
        # Four full blocks, three thin blocks, one isolate, one empty.
        # For the 200 people in a full block, staying is personally best.
        # That fact is specific to this multiset. It is not a prompt rule.
        "must_move": [50, 50, 50, 50, 8, 8, 8, 1, 0],
    }
    if kind == "random":
        while True:
            result = [rng.randrange(51) for _ in range(8)]
            last = 225 - sum(result)
            if 0 <= last <= 50:
                return result + [last]
    if kind not in templates:
        raise ValueError(kind)
    result = templates[kind].copy()
    if kind in ("perturbed", "permuted"):
        rng.shuffle(result)
    elif kind != "uniform":
        result = _orient(result, rng)
    assert sum(result) == 225 and all(0 <= n <= 50 for n in result)
    return result


def agents(kind, seed, mean_density=0.5, contrast=0.3, gear=None, gears=5):
    locations = [
        str(b)
        for b, n in enumerate(populations(kind, seed, mean_density, contrast, gear, gears))
        for _ in range(n)
    ]
    random.Random(seed + 10000).shuffle(locations)
    return [
        {"agent_id": f"R{i}", "residence": loc, "location": loc} for i, loc in enumerate(locations)
    ]
