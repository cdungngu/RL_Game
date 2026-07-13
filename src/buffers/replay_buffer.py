"""Uniform experience replay buffer.

Storage is uint8 for observations (channels-first stacked frames) to keep memory
bounded. Memory ≈ ``2 * capacity * prod(obs_shape)`` bytes (obs + next_obs); for
capacity 100k and (4,84,84) that is ≈ 5.6 GB. Scale ``replay_capacity`` in the
config to available RAM.

Bootstrap masking: only a **true terminal** (``terminated``) zeroes the bootstrap.
A ``truncated`` step (time-limit / wrapper cut) keeps a valid ``next_obs`` and
must still bootstrap, so we store ``terminated`` as the done-mask and keep
``truncated`` separately for bookkeeping.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from . import Batch


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape,
        device: torch.device,
        seed: Optional[int] = None,
    ) -> None:
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.device = device
        self._rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)  # bootstrap mask
        self.n_steps = np.ones(self.capacity, dtype=np.int64)        # 1 for plain DQN

        self.pos = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool = False,
        n_step: int = 1,
    ) -> None:
        # truncated is intentionally not used for the bootstrap mask (see docstring).
        idx = self.pos
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.terminated[idx] = 1.0 if terminated else 0.0
        self.n_steps[idx] = n_step
        self.pos = (self.pos + 1) % self.capacity  # circular indexing
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: Optional[float] = None) -> Batch:
        # beta is accepted for a common interface with PER; unused here.
        indices = self._rng.integers(0, self.size, size=batch_size)
        return self._make_batch(indices, weights=np.ones(batch_size, dtype=np.float32))

    def _make_batch(self, indices: np.ndarray, weights: np.ndarray) -> Batch:
        obs = torch.as_tensor(self.obs[indices], device=self.device)
        next_obs = torch.as_tensor(self.next_obs[indices], device=self.device)
        actions = torch.as_tensor(self.actions[indices], device=self.device)
        rewards = torch.as_tensor(self.rewards[indices], device=self.device)
        dones = torch.as_tensor(self.terminated[indices], device=self.device)
        n_steps = torch.as_tensor(self.n_steps[indices], device=self.device)
        weights_t = torch.as_tensor(weights, device=self.device)
        return Batch(obs, actions, rewards, next_obs, dones, n_steps, weights_t, indices)

    def __len__(self) -> int:
        return self.size
