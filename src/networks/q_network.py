"""Q-networks for Atari DQN.

* ``NatureCNN`` — the classic Mnih et al. 2015 convolutional encoder. The
  flattened feature size is **inferred from a dummy forward pass**, never
  hard-coded, so any ``(C, H, W)`` observation works.
* ``QNetwork`` — plain single-stream head.
* ``DuelingQNetwork`` — value + advantage streams combined as
  ``Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)`` (mean over the *action* dim, per
  sample).

Observations are stored as uint8 in the replay buffer; the networks scale to
``[0, 1]`` internally so callers never juggle dtypes.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class NatureCNN(nn.Module):
    """Convolutional feature extractor shared by both heads."""

    def __init__(self, obs_shape: Sequence[int]) -> None:
        super().__init__()
        in_channels = int(obs_shape[0])
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        # Infer flattened dim with a dummy tensor (no hard-coded 3136).
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            self.feature_dim = int(self.features(dummy).shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def _scale(x: torch.Tensor) -> torch.Tensor:
    # uint8 [0,255] -> float [0,1]; accepts float passthrough for tests.
    return x.float() / 255.0


class QNetwork(nn.Module):
    """Plain DQN: encoder -> 512 -> num_actions."""

    def __init__(self, obs_shape: Sequence[int], num_actions: int) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.encoder = NatureCNN(obs_shape)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(_scale(x)))


class DuelingQNetwork(nn.Module):
    """Dueling DQN: shared encoder, separate value and advantage streams."""

    def __init__(self, obs_shape: Sequence[int], num_actions: int) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.encoder = NatureCNN(obs_shape)
        feat = self.encoder.feature_dim
        self.value_stream = nn.Sequential(
            nn.Linear(feat, 512), nn.ReLU(inplace=True), nn.Linear(512, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(feat, 512), nn.ReLU(inplace=True), nn.Linear(512, self.num_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(_scale(x))
        value = self.value_stream(features)                 # [N, 1]
        advantage = self.advantage_stream(features)         # [N, num_actions]
        # Subtract the per-sample mean advantage over the ACTION dimension.
        return value + advantage - advantage.mean(dim=1, keepdim=True)


def build_q_network(obs_shape: Sequence[int], num_actions: int, dueling: bool) -> nn.Module:
    """Factory used by the agent so the dueling flag lives in config only."""
    if dueling:
        return DuelingQNetwork(obs_shape, num_actions)
    return QNetwork(obs_shape, num_actions)
