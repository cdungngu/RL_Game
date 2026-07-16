"""Dueling Nature-CNN Q-network used by the final Phoenix agent."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class NatureCNN(nn.Module):
    """Convolutional feature extractor with inferred flattened size."""

    def __init__(self, obs_shape: Sequence[int]) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(int(obs_shape[0]), 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True), nn.Flatten(),
        )
        with torch.no_grad():
            self.feature_dim = int(self.features(torch.zeros(1, *obs_shape)).shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DuelingQNetwork(nn.Module):
    """Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)."""

    def __init__(self, obs_shape: Sequence[int], num_actions: int) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.encoder = NatureCNN(obs_shape)
        feat = self.encoder.feature_dim
        self.value_stream = nn.Sequential(nn.Linear(feat, 512), nn.ReLU(inplace=True), nn.Linear(512, 1))
        self.advantage_stream = nn.Sequential(
            nn.Linear(feat, 512), nn.ReLU(inplace=True), nn.Linear(512, self.num_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x.float() / 255.0)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
