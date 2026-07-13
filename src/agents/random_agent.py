"""Random agent — the lower baseline.

It exists to prove the environment, evaluation loop, logging and video recording
all work end-to-end before any learning is involved.
"""
from __future__ import annotations


class RandomAgent:
    def __init__(self, action_space):
        self.action_space = action_space

    def select_action(self, observation):  # noqa: ARG002 - obs unused by design
        return self.action_space.sample()
