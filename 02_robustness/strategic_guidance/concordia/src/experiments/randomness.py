"""Stable independent random streams for each decision stage."""

import hashlib


def derived_seed(seed, *parts):
    if seed is None:
        return None
    key = "|".join(map(str, (seed,) + parts))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
