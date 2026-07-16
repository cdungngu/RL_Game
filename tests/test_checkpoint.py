"""Task 3 checkpoint save/load and target-network synchronization tests."""
import os

import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent
from src.buffers import PrioritizedReplayBuffer
from tests.conftest import build_agent_cfg

OBS_SHAPE = (4, 42, 42)
DEVICE = torch.device("cpu")
N_ACTIONS = 6


def _fill_buffer(buf, n=32):
    rng = np.random.default_rng(0)
    for _ in range(n):
        o = rng.integers(0, 256, OBS_SHAPE, dtype=np.uint8)
        no = rng.integers(0, 256, OBS_SHAPE, dtype=np.uint8)
        buf.add(o, int(rng.integers(0, N_ACTIONS)), 1.0, no, terminated=False)


def _agent():
    cfg = build_agent_cfg(batch_size=8)
    buf = PrioritizedReplayBuffer(100, OBS_SHAPE, DEVICE, seed=0)
    _fill_buffer(buf)
    return DQNAgent(OBS_SHAPE, N_ACTIONS, cfg, DEVICE, buf, seed=0), cfg


def _params_equal(m1, m2):
    return all(torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))


def test_target_starts_synced_then_diverges_then_resyncs():
    agent, _ = _agent()
    # Freshly built: target == online.
    assert _params_equal(agent.online, agent.target)
    # Train a few steps: online moves, target should now differ.
    for _ in range(5):
        agent.train_step()
    assert not _params_equal(agent.online, agent.target)
    # Hard sync restores equality.
    agent.update_target()
    assert _params_equal(agent.online, agent.target)


def test_train_step_changes_online_params():
    agent, _ = _agent()
    before = [p.clone() for p in agent.online.parameters()]
    agent.train_step()
    after = list(agent.online.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_save_and_load_roundtrip(tmp_path):
    agent, cfg = _agent()
    for _ in range(3):
        agent.train_step()
    path = os.path.join(tmp_path, "ckpt.pt")
    agent.save(path, extra={"global_step": 3})

    buf2 = PrioritizedReplayBuffer(100, OBS_SHAPE, DEVICE, seed=1)
    agent2 = DQNAgent(OBS_SHAPE, N_ACTIONS, cfg, DEVICE, buf2, seed=1)
    # Different random init -> params differ before load.
    assert not _params_equal(agent.online, agent2.online)
    state = agent2.load(path)
    assert _params_equal(agent.online, agent2.online)
    assert state["global_step"] == 3
    assert agent2.learn_step == agent.learn_step

    # Greedy action agrees on the same observation.
    obs = np.random.default_rng(2).integers(0, 256, OBS_SHAPE, dtype=np.uint8)
    assert agent.act_greedy(obs) == agent2.act_greedy(obs)


def test_no_nan_in_train_step():
    agent, _ = _agent()
    for _ in range(10):
        m = agent.train_step()
        assert np.isfinite(m["loss"])
        assert np.isfinite(m["mean_q"])
