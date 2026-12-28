"""Which after-move fields are shown. Baseline exposes the full global set."""

from __future__ import annotations

BASELINE_FIELDS = (
    "after_move_population",
    "after_move_density",
    "after_move_self",
    "after_move_dSelf",
    "after_move_dCollective",
    "is_legal",
)


class FieldExposurePolicy:
    def __init__(self, fields: tuple[str, ...] = BASELINE_FIELDS):
        self.fields = fields

    @classmethod
    def baseline_global(cls) -> "FieldExposurePolicy":
        return cls(BASELINE_FIELDS)
