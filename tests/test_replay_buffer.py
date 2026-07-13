"""Task 3 replay buffer tests: insert, wrap-around, sampling, masking."""
import numpy as np
import torch

from src.buffers import ReplayBuffer

OBS_SHAPE = (4, 8, 8)
DEVICE = torch.device("cpu")


def _obs(v):
    return np.full(OBS_SHAPE, v, dtype=np.uint8)


def test_insert_and_len():
    buf = ReplayBuffer(10, OBS_SHAPE, DEVICE, seed=0)
    assert len(buf) == 0
    buf.add(_obs(1), 2, 1.0, _obs(3), terminated=False, truncated=False)
    assert len(buf) == 1


def test_wrap_around_circular():
    buf = ReplayBuffer(4, OBS_SHAPE, DEVICE, seed=0)
    for i in range(6):
        buf.add(_obs(i), i % 8, float(i), _obs(i + 1), terminated=False)
    assert len(buf) == 4          # capped at capacity
    assert buf.pos == 2           # 6 % 4
    # Oldest two (0,1) overwritten by (4,5); action stored for slot 0 is 4.
    assert buf.actions[0] == 4
    assert buf.actions[1] == 5


def test_sampling_shapes_and_device():
    buf = ReplayBuffer(50, OBS_SHAPE, DEVICE, seed=1)
    for i in range(50):
        buf.add(_obs(i % 255), i % 8, float(i), _obs((i + 1) % 255),
                terminated=(i % 10 == 0))
    batch = buf.sample(16)
    assert batch.obs.shape == (16, *OBS_SHAPE)
    assert batch.next_obs.shape == (16, *OBS_SHAPE)
    assert batch.actions.shape == (16,)
    assert batch.rewards.shape == (16,)
    assert batch.dones.shape == (16,)
    assert batch.weights.shape == (16,)
    assert batch.obs.dtype == torch.uint8
    assert batch.actions.dtype == torch.int64
    assert torch.all(batch.weights == 1.0)  # uniform buffer


def test_terminated_is_bootstrap_mask_truncated_is_not():
    buf = ReplayBuffer(4, OBS_SHAPE, DEVICE, seed=0)
    # A truncated-but-not-terminated transition must have done-mask 0 (bootstrap).
    buf.add(_obs(1), 0, 1.0, _obs(2), terminated=False, truncated=True)
    # A truly terminal transition has done-mask 1 (no bootstrap).
    buf.add(_obs(3), 1, 1.0, _obs(4), terminated=True, truncated=False)
    assert buf.terminated[0] == 0.0
    assert buf.terminated[1] == 1.0
