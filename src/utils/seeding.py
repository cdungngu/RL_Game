"""Reproducibility helpers. A single master seed flows through numpy, torch and
the environment. ALE itself is only reproducible within the limits it allows
(sticky actions and internal RNG), which is why we seed at env.reset(seed=...)."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    """Seed python, numpy and torch RNGs.

    ``deterministic_torch`` trades speed for bit-reproducibility; we leave it off
    by default for training throughput and on for tests when needed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
