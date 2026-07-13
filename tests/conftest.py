"""Pytest configuration: ensure the project root is importable as ``src``."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def build_agent_cfg(double=False, dueling=False, per=False, nstep_n=1,
                    gamma=0.99, lr=1e-3, batch_size=4):
    """Minimal in-memory config for CPU agent unit tests (no YAML/env needed)."""
    from src.config import AttrDict
    return AttrDict({
        "algorithm": {
            "name": "test", "double_dqn": double, "dueling": dueling,
            "gamma": gamma, "learning_rate": lr, "batch_size": batch_size,
            "replay_capacity": 100, "learning_starts": 0, "train_frequency": 1,
            "target_update_frequency": 10, "gradient_clip_norm": 10.0,
        },
        "per": {"enabled": per, "alpha": 0.6, "beta_start": 0.4, "beta_end": 1.0,
                "beta_anneal_steps": 1000, "priority_epsilon": 1e-6},
        "n_step": {"enabled": nstep_n > 1, "n": nstep_n},
    })
