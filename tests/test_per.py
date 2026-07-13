"""Task 8 Prioritized Experience Replay tests."""
import numpy as np
import torch

from src.buffers.sum_tree import SumTree
from src.buffers.prioritized import PrioritizedReplayBuffer

OBS_SHAPE = (4, 8, 8)
DEVICE = torch.device("cpu")


def _obs(v):
    return np.full(OBS_SHAPE, v % 256, dtype=np.uint8)


# ------------------------------------------------------------------ sum tree
def test_sum_tree_total_and_find():
    tree = SumTree(4)
    tree.update(0, 1.0)
    tree.update(1, 2.0)
    tree.update(2, 3.0)
    tree.update(3, 4.0)
    assert abs(tree.total() - 10.0) < 1e-9
    # Cumulative ranges: [0,1)->0, [1,3)->1, [3,6)->2, [6,10)->3.
    assert tree.find_prefixsum_idx(0.5) == 0
    assert tree.find_prefixsum_idx(2.5) == 1
    assert tree.find_prefixsum_idx(5.5) == 2
    assert tree.find_prefixsum_idx(9.5) == 3


def test_sum_tree_update_reflects_in_total():
    tree = SumTree(4)
    for i in range(4):
        tree.update(i, 1.0)
    assert abs(tree.total() - 4.0) < 1e-9
    tree.update(2, 5.0)
    assert abs(tree.total() - 8.0) < 1e-9


# ------------------------------------------------------------------ PER buffer
def _fill(buf, n):
    for i in range(n):
        buf.add(_obs(i), i % 4, float(i), _obs(i + 1), terminated=False)


def test_high_priority_sampled_more_often():
    buf = PrioritizedReplayBuffer(64, OBS_SHAPE, DEVICE, alpha=1.0, seed=0)
    _fill(buf, 50)
    # Make index 7 dominate; everything else tiny.
    lows = np.arange(50)
    buf.update_priorities(lows, np.full(50, 0.01))
    buf.update_priorities(np.array([7]), np.array([100.0]))
    counts = np.zeros(50)
    for _ in range(60):
        batch = buf.sample(16, beta=0.4)
        for idx in batch.indices:
            counts[idx] += 1
    assert counts[7] == counts.max()
    assert counts[7] > counts.sum() * 0.5  # dominates sampling


def test_sample_returns_valid_indices_and_weights():
    buf = PrioritizedReplayBuffer(64, OBS_SHAPE, DEVICE, alpha=0.6, seed=1)
    _fill(buf, 40)
    batch = buf.sample(16, beta=0.5)
    assert batch.indices.shape == (16,)
    assert np.all(batch.indices >= 0) and np.all(batch.indices < len(buf))
    w = batch.weights.cpu().numpy()
    assert np.all(w > 0) and np.all(w <= 1.0 + 1e-6)   # normalised by max
    assert abs(w.max() - 1.0) < 1e-6


def test_beta_increases_weight_spread():
    buf = PrioritizedReplayBuffer(64, OBS_SHAPE, DEVICE, alpha=1.0, seed=2)
    _fill(buf, 50)
    buf.update_priorities(np.arange(50), np.linspace(0.1, 5.0, 50))
    # Larger beta -> stronger correction -> smaller minimum (more spread below 1).
    w_low = buf.sample(32, beta=0.0).weights.cpu().numpy()
    w_high = buf.sample(32, beta=1.0).weights.cpu().numpy()
    assert abs(w_low.min() - 1.0) < 1e-6      # beta=0 => all weights equal 1
    assert w_high.min() < 1.0


def test_priority_update_changes_leaf_and_never_zero():
    buf = PrioritizedReplayBuffer(16, OBS_SHAPE, DEVICE, alpha=0.6, seed=3)
    _fill(buf, 10)
    before = buf.tree.leaf(3)
    buf.update_priorities(np.array([3]), np.array([50.0]))
    after = buf.tree.leaf(3)
    assert after > before
    # Zero TD error must not produce a zero priority (epsilon floor).
    buf.update_priorities(np.array([4]), np.array([0.0]))
    assert buf.tree.leaf(4) > 0.0


def test_new_transitions_get_max_priority():
    buf = PrioritizedReplayBuffer(16, OBS_SHAPE, DEVICE, alpha=1.0, seed=4)
    _fill(buf, 5)
    buf.update_priorities(np.arange(5), np.array([1.0, 2.0, 3.0, 10.0, 1.0]))
    assert buf.max_priority == 10.0
    buf.add(_obs(99), 0, 1.0, _obs(100), terminated=False)
    # The just-added leaf (index 5) should hold max_priority**alpha = 10.
    assert abs(buf.tree.leaf(5) - 10.0) < 1e-6


def test_wraparound_keeps_tree_consistent():
    buf = PrioritizedReplayBuffer(8, OBS_SHAPE, DEVICE, alpha=1.0, seed=5)
    _fill(buf, 12)  # wraps twice past capacity 8
    assert len(buf) == 8
    # Sum tree total equals sum over the 8 live leaves.
    live_sum = sum(buf.tree.leaf(i) for i in range(8))
    assert abs(buf.tree.total() - live_sum) < 1e-6
    batch = buf.sample(8, beta=0.4)
    assert np.all(batch.indices < 8)
