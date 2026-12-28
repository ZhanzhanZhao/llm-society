"""Sliding window of collective reward after each resident decision step."""

from __future__ import annotations

from collections import deque

from src.opd.data_models import CollectiveRewardHistory


class CollectiveRewardWindow:
    def __init__(self, window_size: int, unit: str = "resident_decision_step", order: str = "oldest_to_newest"):
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if order != "oldest_to_newest":
            raise ValueError("baseline history order is oldest_to_newest")
        self.window_size = window_size
        self.unit = unit
        self.order = order
        self._values: deque[float] = deque(maxlen=window_size)

    def append(self, collective_reward: float) -> None:
        self._values.append(float(collective_reward))

    def snapshot(self) -> CollectiveRewardHistory:
        values = tuple(self._values)
        return CollectiveRewardHistory(
            unit=self.unit,
            window_size=self.window_size,
            observed_length=len(values),
            order=self.order,
            values=values,
        )
