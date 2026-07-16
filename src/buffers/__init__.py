"""Prioritized replay and the N-step accumulator for the final agent."""
from collections import namedtuple

Batch = namedtuple(
    "Batch",
    ["obs", "actions", "rewards", "next_obs", "dones", "n_steps", "weights", "indices"],
)

from .prioritized import PrioritizedReplayBuffer  # noqa: E402
from .nstep import NStepAccumulator  # noqa: E402

__all__ = ["Batch", "PrioritizedReplayBuffer", "NStepAccumulator"]
