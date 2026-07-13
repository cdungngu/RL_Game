"""Array-based sum tree for O(log N) prioritized sampling.

Leaves hold transition priorities (already raised to ``alpha``). Internal nodes
hold the sum of their children, so the root is the total priority mass and
``find_prefixsum_idx`` descends to the leaf owning a given cumulative mass in
O(log N).
"""
from __future__ import annotations

import numpy as np


class SumTree:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        # Full binary tree stored in an array; leaves live at [capacity, 2*capacity).
        self.tree = np.zeros(2 * self.capacity, dtype=np.float64)

    def total(self) -> float:
        return float(self.tree[1])

    def update(self, data_idx: int, value: float) -> None:
        """Set the priority of leaf ``data_idx`` and propagate the delta upward."""
        pos = data_idx + self.capacity
        self.tree[pos] = value
        pos //= 2
        while pos >= 1:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            pos //= 2

    def leaf(self, data_idx: int) -> float:
        return float(self.tree[data_idx + self.capacity])

    def find_prefixsum_idx(self, prefixsum: float) -> int:
        """Return the leaf index whose cumulative range contains ``prefixsum``."""
        assert 0 <= prefixsum <= self.total() + 1e-5
        idx = 1
        while idx < self.capacity:  # descend until we reach a leaf node
            left = 2 * idx
            if self.tree[left] >= prefixsum:
                idx = left
            else:
                prefixsum -= self.tree[left]
                idx = left + 1
        return idx - self.capacity
