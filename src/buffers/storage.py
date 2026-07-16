"""Shared circular transition storage used internally by prioritized replay."""
from __future__ import annotations

import numpy as np
import torch

from . import Batch


class TransitionStorage:
    """Uint8 circular storage; sampling is implemented by PER only."""

    def __init__(self, capacity: int, obs_shape, device: torch.device, seed=None) -> None:
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.device = device
        self._rng = np.random.default_rng(seed)
        self.obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.n_steps = np.ones(self.capacity, dtype=np.int64)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated, truncated=False, n_step=1) -> None:
        idx = self.pos
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.terminated[idx] = float(terminated)
        self.n_steps[idx] = n_step
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _make_batch(self, indices: np.ndarray, weights: np.ndarray) -> Batch:
        return Batch(
            torch.as_tensor(self.obs[indices], device=self.device),
            torch.as_tensor(self.actions[indices], device=self.device),
            torch.as_tensor(self.rewards[indices], device=self.device),
            torch.as_tensor(self.next_obs[indices], device=self.device),
            torch.as_tensor(self.terminated[indices], device=self.device),
            torch.as_tensor(self.n_steps[indices], device=self.device),
            torch.as_tensor(weights, device=self.device),
            indices,
        )

    def __len__(self) -> int:
        return self.size
