"""Dueling Double DQN agent with prioritized replay and N-step targets."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..networks.q_network import DuelingQNetwork
from ..utils.checkpoint import load_checkpoint, save_checkpoint


class DQNAgent:
    def __init__(self, obs_shape, num_actions: int, cfg, device: torch.device, buffer, seed: int = 0):
        self.device = device
        self.num_actions = int(num_actions)
        self.buffer = buffer

        algo = cfg.algorithm
        self.gamma = float(algo.gamma)
        self.batch_size = int(algo.batch_size)
        self.grad_clip = float(algo.gradient_clip_norm)
        self.priority_eps = float(cfg.per.priority_epsilon)

        self.online = DuelingQNetwork(obs_shape, self.num_actions).to(device)
        self.target = DuelingQNetwork(obs_shape, self.num_actions).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()  # target net is never trained

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(algo.learning_rate))
        self._rng = np.random.default_rng(seed)
        self.learn_step = 0

    # ------------------------------------------------------------------ actions
    def _obs_to_tensor(self, obs_np: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(obs_np, device=self.device).unsqueeze(0)

    def select_action(self, obs_np: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action for data collection."""
        if self._rng.random() < epsilon:
            return int(self._rng.integers(0, self.num_actions))
        return self.act_greedy(obs_np)

    @torch.no_grad()
    def act_greedy(self, obs_np: np.ndarray) -> int:
        q = self.online(self._obs_to_tensor(obs_np))
        return int(q.argmax(dim=1).item())

    @torch.no_grad()
    def q_stats(self, obs_np: np.ndarray):
        """(mean_q, max_q) for the given state — overestimation diagnostics."""
        q = self.online(self._obs_to_tensor(obs_np))
        return float(q.mean().item()), float(q.max().item())

    # ------------------------------------------------------------------ targets
    def compute_target(self, batch) -> torch.Tensor:
        """Bellman target y for a sampled batch (no gradient)."""
        with torch.no_grad():
            next_q_target = self.target(batch.next_obs)               # [B, A]
            next_actions = self.online(batch.next_obs).argmax(dim=1, keepdim=True)
            next_q = next_q_target.gather(1, next_actions).squeeze(1)
            discount = self.gamma ** batch.n_steps.float()           # gamma^n per sample
            y = batch.rewards + discount * (1.0 - batch.dones) * next_q
        return y

    # ------------------------------------------------------------------ update
    def train_step(self, beta: Optional[float] = None) -> Optional[Dict[str, float]]:
        if len(self.buffer) < self.batch_size:
            return None
        batch = self.buffer.sample(self.batch_size, beta=beta)

        y = self.compute_target(batch)
        q_all = self.online(batch.obs)                                # [B, A]
        q = q_all.gather(1, batch.actions.unsqueeze(1)).squeeze(1)    # [B]

        td_error = y - q
        per_sample_loss = F.smooth_l1_loss(q, y, reduction="none")   # Huber
        loss = (batch.weights * per_sample_loss).mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip and self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        self.learn_step += 1

        new_priorities = td_error.detach().abs().cpu().numpy() + self.priority_eps
        self.buffer.update_priorities(batch.indices, new_priorities)

        with torch.no_grad():
            return {
                "loss": float(loss.item()),
                "mean_q": float(q_all.mean().item()),
                "max_q": float(q_all.max().item()),
                "mean_td_error": float(td_error.abs().mean().item()),
                "mean_target": float(y.mean().item()),
            }

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # ------------------------------------------------------------------ io
    def state_dict(self) -> Dict:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "learn_step": self.learn_step,
        }

    def save(self, path: str, extra: Optional[Dict] = None) -> None:
        state = self.state_dict()
        if extra:
            state.update(extra)
        save_checkpoint(state, path)

    def load(self, path: str, map_location=None) -> Dict:
        state = load_checkpoint(path, map_location=map_location or self.device)
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self.learn_step = int(state.get("learn_step", 0))
        return state
