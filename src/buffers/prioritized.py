"""Prioritized Experience Replay (proportional variant, Schaul et al. 2016).

Built on the uniform :class:`ReplayBuffer` (same uint8 storage / circular index);
adds a sum tree over ``priority**alpha`` for O(log N) proportional sampling.

* New transitions enter with the current **max priority** so they are sampled at
  least once before their TD error is known.
* ``P(i) = p_i^alpha / sum_k p_k^alpha`` (sum tree stores ``p^alpha``).
* IS weight ``w_i = (N * P(i))^(-beta)``, normalised by ``max(w)`` in the batch
  (matches the project spec) so weights only scale the update *down*.
* After each update the agent passes back ``p_i = |delta_i| + epsilon`` and we
  refresh the leaf and the running max priority.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from . import Batch
from .replay_buffer import ReplayBuffer
from .sum_tree import SumTree


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(
        self,
        capacity: int,
        obs_shape,
        device: torch.device,
        alpha: float = 0.6,
        seed: Optional[int] = None,
        priority_epsilon: float = 1e-6,
    ) -> None:
        super().__init__(capacity, obs_shape, device, seed=seed)
        self.alpha = float(alpha)
        self.priority_epsilon = float(priority_epsilon)
        self.tree = SumTree(self.capacity)
        self.max_priority = 1.0  # priority given to brand-new transitions

    def add(self, obs, action, reward, next_obs, terminated, truncated=False, n_step=1) -> None:
        idx = self.pos
        super().add(obs, action, reward, next_obs, terminated, truncated, n_step)
        self.tree.update(idx, self.max_priority ** self.alpha)

    def sample(self, batch_size: int, beta: Optional[float] = 0.4) -> Batch:
        beta = 0.4 if beta is None else float(beta)
        indices, probs = self._sample_proportional(batch_size)
        # Importance-sampling weights, normalised by the batch max.
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()
        return self._make_batch(indices, weights.astype(np.float32))

    def _sample_proportional(self, batch_size: int):
        total = self.tree.total()
        # Stratified sampling: one draw per equal-mass segment reduces variance.
        segment = total / batch_size
        indices = np.empty(batch_size, dtype=np.int64)
        for i in range(batch_size):
            mass = self._rng.uniform(segment * i, segment * (i + 1))
            idx = self.tree.find_prefixsum_idx(mass)
            # Safety net against boundary rounding into an unfilled slot.
            if idx >= self.size:
                idx = self.size - 1
            indices[i] = idx
        p_alpha = np.array([self.tree.leaf(int(i)) for i in indices], dtype=np.float64)
        probs = p_alpha / total
        return indices, probs

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """``priorities`` are ``|delta| + epsilon`` supplied by the agent."""
        priorities = np.asarray(priorities, dtype=np.float64)
        priorities = np.maximum(priorities, self.priority_epsilon)  # never zero
        for idx, p in zip(np.asarray(indices, dtype=np.int64), priorities):
            self.tree.update(int(idx), float(p) ** self.alpha)
        self.max_priority = max(self.max_priority, float(priorities.max()))
