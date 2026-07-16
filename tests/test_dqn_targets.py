"""Target-computation tests for the final Double-DQN agent."""
import numpy as np
import torch
import torch.nn as nn

from src.agents.dqn_agent import DQNAgent
from src.buffers import Batch, PrioritizedReplayBuffer
from tests.conftest import build_agent_cfg

OBS_SHAPE = (4, 42, 42)
DEVICE = torch.device("cpu")


class ConstQNet(nn.Module):
    def __init__(self, q_values):
        super().__init__()
        self.q = nn.Parameter(torch.tensor(q_values, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        return self.q.unsqueeze(0).expand(x.shape[0], -1)


def _make_agent(q_online, q_target):
    cfg = build_agent_cfg()
    buffer = PrioritizedReplayBuffer(100, OBS_SHAPE, DEVICE, seed=0)
    agent = DQNAgent(OBS_SHAPE, len(q_online), cfg, DEVICE, buffer, seed=0)
    agent.online, agent.target = ConstQNet(q_online), ConstQNet(q_target)
    return agent


def _batch(reward, done, n_step=3):
    obs = torch.zeros((1, *OBS_SHAPE), dtype=torch.uint8)
    return Batch(obs, torch.tensor([0]), torch.tensor([reward]), obs,
                 torch.tensor([done]), torch.tensor([n_step]), torch.ones(1), np.array([0]))


def test_double_target_uses_online_argmax_evaluated_by_target():
    agent = _make_agent([0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(reward=1.0, done=0.0, n_step=1))
    assert abs(float(y.item()) - (1.0 + 0.99 * 0.3)) < 1e-5


def test_terminal_masks_bootstrap():
    agent = _make_agent([0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    assert abs(float(agent.compute_target(_batch(1.0, 1.0)).item()) - 1.0) < 1e-6


def test_nstep_discount_exponent():
    agent = _make_agent([0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    y = agent.compute_target(_batch(2.0, 0.0, n_step=3))
    assert abs(float(y.item()) - (2.0 + 0.99 ** 3 * 0.3)) < 1e-5


def test_target_network_receives_no_gradient():
    agent = _make_agent([0.1, 0.2, 0.9], [0.5, 0.7, 0.3])
    assert not agent.compute_target(_batch(1.0, 0.0)).requires_grad
