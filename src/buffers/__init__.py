"""Replay buffers and the N-step accumulator.

``Batch`` is the uniform interface every buffer returns so the agent's train
step is identical for uniform and prioritized replay (uniform sets ``weights=1``
and ``indices`` to the sampled positions). ``n_steps`` is the per-transition step
count (all 1 for the plain uniform buffer; varies with the N-step accumulator).
"""
from collections import namedtuple

Batch = namedtuple(
    "Batch",
    ["obs", "actions", "rewards", "next_obs", "dones", "n_steps", "weights", "indices"],
)

from .replay_buffer import ReplayBuffer  # noqa: E402
from .prioritized import PrioritizedReplayBuffer  # noqa: E402
from .nstep import NStepAccumulator  # noqa: E402

__all__ = ["Batch", "ReplayBuffer", "PrioritizedReplayBuffer", "NStepAccumulator"]
