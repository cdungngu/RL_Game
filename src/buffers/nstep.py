"""N-step return accumulator.

Sits between the environment and the replay buffer. It buffers the last ``n``
transitions of the *current* episode and emits, for the oldest transition, a
single n-step transition::

    R_t^(n) = sum_{k=0}^{n-1} gamma^k * r_{t+k}
    stored  = (s_t, a_t, R_t^(n), s_{t+n}, terminated_n, truncated_n, n_actual)

so the agent's bootstrap discount becomes ``gamma ** n_actual``. If a terminal
occurs inside the window the sum stops there (``n_actual < n``), the true-terminal
mask is set, and ``s_{t+n}`` is the terminal next state. Only a real
``terminated`` sets the bootstrap mask; ``truncated`` keeps the mask off so the
target still bootstraps from the (valid) truncation state.

The caller must ``flush()`` on episode end so no tail transitions are lost.
``n=1`` reproduces one-step DQN exactly.
"""
from __future__ import annotations

from collections import deque
from typing import List, Tuple

import numpy as np

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool, bool, int]


class NStepAccumulator:
    def __init__(self, n: int, gamma: float) -> None:
        assert n >= 1
        self.n = int(n)
        self.gamma = float(gamma)
        self._buf: deque = deque()

    def reset(self) -> None:
        self._buf.clear()

    def push(self, obs, action, reward, next_obs, terminated, truncated) -> List[Transition]:
        """Append one env transition; return any ready n-step transition(s)."""
        self._buf.append((
            np.array(obs, copy=True), int(action), float(reward),
            np.array(next_obs, copy=True), bool(terminated), bool(truncated),
        ))
        out: List[Transition] = []
        if len(self._buf) >= self.n:
            out.append(self._emit_from_left())
            self._buf.popleft()
        return out

    def flush(self) -> List[Transition]:
        """Emit every remaining partial transition at episode end; empties the buffer."""
        out: List[Transition] = []
        while self._buf:
            out.append(self._emit_from_left())
            self._buf.popleft()
        return out

    def _emit_from_left(self) -> Transition:
        """Build the n-step transition starting at the leftmost buffered step."""
        cum_reward = 0.0
        next_state = None
        terminated_n = False
        truncated_n = False
        steps = 0
        for k in range(min(self.n, len(self._buf))):
            _s, _a, r, s_next, term, trunc = self._buf[k]
            cum_reward += (self.gamma ** k) * r
            next_state = s_next
            steps = k + 1
            if term:
                terminated_n = True
                break
            if trunc:
                truncated_n = True   # bootstrap kept on (mask uses terminated only)
                break
            if steps == self.n:
                break
        s0, a0 = self._buf[0][0], self._buf[0][1]
        return (s0, a0, cum_reward, next_state, terminated_n, truncated_n, steps)
