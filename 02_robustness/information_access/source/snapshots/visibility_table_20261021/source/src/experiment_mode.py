"""Shared experiment-mode helpers.

original  : paper Schelling + optional BBS (no visibility filter, no deception).
deception : RQ2 — visibility {all, neighborhood, own} + structured posts + lie log.
"""

ORIGINAL_ALIASES = {"original", "baseline", "altruism"}
DECEPTION_ALIASES = {"deception", "rq2", "visibility"}
VALID_MODES = ("original", "deception")


def normalize_experiment_mode(value, default="deception"):
    raw = (value if value is not None else default) or default
    mode = str(raw).strip().lower()
    if mode in ORIGINAL_ALIASES:
        return "original"
    if mode in DECEPTION_ALIASES:
        return "deception"
    raise ValueError(
        f"Unknown experiment_mode '{value}'. Use original or deception "
        f"(aliases: {sorted(ORIGINAL_ALIASES | DECEPTION_ALIASES)})."
    )


def is_original_mode(value):
    return normalize_experiment_mode(value) == "original"
