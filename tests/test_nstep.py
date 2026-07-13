"""Task 9 N-step accumulator tests with hand-computed returns."""
import numpy as np

from src.buffers.nstep import NStepAccumulator

GAMMA = 0.9


def _obs(v):
    return np.full((1,), v, dtype=np.uint8)


def _push_seq(acc, rewards, terminal_last=False, truncate_last=False):
    """Push a sequence; returns all emitted transitions (push + flush)."""
    emitted = []
    n = len(rewards)
    for i, r in enumerate(rewards):
        last = i == n - 1
        term = terminal_last and last
        trunc = truncate_last and last
        emitted += acc.push(_obs(i), i, r, _obs(i + 1), term, trunc)
        if term or trunc:
            emitted += acc.flush()
    return emitted


def test_three_step_return_hand_value():
    acc = NStepAccumulator(n=3, gamma=GAMMA)
    # Push exactly 3 non-terminal steps; first full n-step emits on the 3rd push.
    out = []
    out += acc.push(_obs(0), 0, 1.0, _obs(1), False, False)
    out += acc.push(_obs(1), 1, 2.0, _obs(2), False, False)
    out += acc.push(_obs(2), 2, 3.0, _obs(3), False, False)
    assert len(out) == 1
    s0, a0, R, s_next, term, trunc, steps = out[0]
    expected = 1 + GAMMA * 2 + GAMMA ** 2 * 3  # = 5.23
    assert abs(R - expected) < 1e-9
    assert steps == 3
    assert term is False
    assert np.array_equal(s_next, _obs(3))  # state at t+n


def test_n1_equals_one_step():
    acc = NStepAccumulator(n=1, gamma=GAMMA)
    out = acc.push(_obs(0), 5, 7.0, _obs(1), False, False)
    assert len(out) == 1
    _, a0, R, s_next, term, _, steps = out[0]
    assert R == 7.0 and steps == 1 and a0 == 5
    assert np.array_equal(s_next, _obs(1))


def test_episode_ends_exactly_at_n():
    acc = NStepAccumulator(n=3, gamma=GAMMA)
    out = _push_seq(acc, [1.0, 2.0, 3.0], terminal_last=True)
    # 3 transitions total (one per start index), all bootstrapping into terminal.
    assert len(out) == 3
    # First (from t=0): full 3-step return, terminated.
    R0 = out[0][2]
    assert abs(R0 - (1 + GAMMA * 2 + GAMMA ** 2 * 3)) < 1e-9
    assert out[0][4] is True and out[0][6] == 3   # index 6 == n_actual (steps)
    # Last (from t=2): single reward, terminated.
    assert abs(out[2][2] - 3.0) < 1e-9 and out[2][6] == 1
    assert out[2][4] is True


def test_episode_shorter_than_n():
    acc = NStepAccumulator(n=5, gamma=GAMMA)
    out = _push_seq(acc, [1.0, 2.0], terminal_last=True)
    assert len(out) == 2
    # From t=0: 1 + gamma*2, 2 steps, terminated.
    assert abs(out[0][2] - (1 + GAMMA * 2)) < 1e-9
    assert out[0][6] == 2 and out[0][4] is True
    assert abs(out[1][2] - 2.0) < 1e-9 and out[1][6] == 1


def test_truncation_keeps_bootstrap_mask_off():
    acc = NStepAccumulator(n=3, gamma=GAMMA)
    out = _push_seq(acc, [1.0, 2.0], truncate_last=True)
    # All emitted transitions are truncated, not terminated -> terminated flag False.
    for tr in out:
        assert tr[4] is False   # terminated flag off
        assert tr[5] is True    # truncated flag on
    assert any(tr[6] < 3 for tr in out)  # partial windows (n_actual < n)


def test_flush_empties_buffer():
    acc = NStepAccumulator(n=3, gamma=GAMMA)
    acc.push(_obs(0), 0, 1.0, _obs(1), False, False)
    acc.push(_obs(1), 1, 1.0, _obs(2), False, False)
    flushed = acc.flush()
    assert len(flushed) == 2
    assert len(acc._buf) == 0


def test_next_state_is_t_plus_n():
    acc = NStepAccumulator(n=2, gamma=1.0)
    acc.push(_obs(0), 0, 1.0, _obs(1), False, False)
    out = acc.push(_obs(1), 1, 1.0, _obs(2), False, False)
    # With gamma=1, R = 1 + 1 = 2; next state is s at t+2 == _obs(2).
    assert out[0][2] == 2.0
    assert np.array_equal(out[0][3], _obs(2))


def test_discount_exponents_with_four_steps():
    acc = NStepAccumulator(n=4, gamma=0.5)
    rewards = [1.0, 1.0, 1.0, 1.0]
    out = []
    for i, r in enumerate(rewards):
        out += acc.push(_obs(i), i, r, _obs(i + 1), False, False)
    # Emits once (on 4th push): 1 + .5 + .25 + .125 = 1.875
    assert len(out) == 1
    assert abs(out[0][2] - 1.875) < 1e-9
