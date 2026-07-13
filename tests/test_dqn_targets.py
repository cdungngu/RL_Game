"""Task 4/5 target-computation tests with hand-computed values.

We replace the online/target networks with constant-Q stubs so the Bellman
target is fully determined and can be checked against arithmetic done by hand.
"""
import numpy as np
import torch
import torch.nn as nn

from src.agents.dqn_agent import DQNAgent
from src.buffers import Batch, ReplayBuffer
from tests.conftest import build_agent_cfg

OBS_SHAPE = (4, 42, 42)
DEVICE = torch.device("cpu")


class ConstQNet(nn.Module):
    """Returns a fixed [B, A] Q tensor regardless of input."""

    def __init__(self, q_values):
        super().__init__()
        self.q = nn.Parameter(torch.tensor(q_values, dtype=torch.float32),
                              requires_grad=False)

    def forward(self, x):
        return self.q.unsqueeze(0).expand(x.shape[0], -1)


def _make_agent(double, q_online, q_target):
    cfg = build_agent_cfg(double=double)
    buf = ReplayBuffer(100, OBS_SHAPE, DEVICE, seed=0)
    agent = DQNAgent(OBS_SHAPE, len(q_online), cfg, DEVICE, buf, seed=0)
    agent.online = ConstQNet(q_online)
    agent.target = ConstQNet(q_target)
    return agent


def _batch(reward, done, n_step=1):
    obs = torch.zeros((1, *OBS_SHAPE), dtype=torch.uint8)
    return Batch(
        obs=obs, actions=torch.tensor([0]),
        rewards=torch.tensor([reward], dtype=torch.float32),
        next_obs=obs, dones=torch.tensor([done], dtype=torch.float32),
        n_steps=torch.tensor([n_step]), weights=torch.ones(1), indices=np.array([0]),
    )


def test_vanilla_target_uses_max_q_target():
    # online argmax=2 (0.1,0.2,0.9), target max=0.7
    agent = _make_agent(False, [0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(reward=1.0, done=0.0))
    expected = 1.0 + 0.99 * 0.7  # gamma * max(q_target)
    assert abs(float(y.item()) - expected) < 1e-5


def test_double_target_uses_online_argmax_evaluated_by_target():
    # online argmax = index 2; target value at index 2 = 0.3 (NOT its max 0.7)
    agent = _make_agent(True, [0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(reward=1.0, done=0.0))
    expected = 1.0 + 0.99 * 0.3  # gamma * q_target[argmax q_online]
    assert abs(float(y.item()) - expected) < 1e-5


def test_double_and_vanilla_differ_when_argmaxes_differ():
    q_online = [0.1, 0.2, 0.9]   # argmax 2
    q_target = [0.5, 0.7, 0.3]   # argmax 1
    y_van = _make_agent(False, q_online, q_target).compute_target(_batch(1.0, 0.0))
    y_dbl = _make_agent(True, q_online, q_target).compute_target(_batch(1.0, 0.0))
    assert abs(float(y_van.item()) - float(y_dbl.item())) > 1e-3


def test_terminal_masks_bootstrap():
    agent = _make_agent(False, [0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(reward=1.0, done=1.0))
    assert abs(float(y.item()) - 1.0) < 1e-6  # done -> y = reward only


def test_nstep_discount_exponent():
    agent = _make_agent(False, [0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(reward=2.0, done=0.0, n_step=3))
    expected = 2.0 + (0.99 ** 3) * 0.7
    assert abs(float(y.item()) - expected) < 1e-5


def test_target_network_receives_no_gradient():
    agent = _make_agent(True, [0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(1.0, 0.0))
    assert not y.requires_grad
