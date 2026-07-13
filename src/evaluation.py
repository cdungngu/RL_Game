"""Shared evaluation utilities used by the random baseline, DQN evaluation and
the comparison script. Keeping one implementation guarantees every agent is
scored the same way (same env, same greedy protocol, raw rewards)."""
from __future__ import annotations

import csv
import json
import os
from statistics import mean, median, pstdev
from typing import Callable, Dict, List, Optional

import numpy as np


def run_episodes(
    env,
    select_action: Callable[[np.ndarray], int],
    n_episodes: int,
    base_seed: Optional[int] = None,
    q_fn: Optional[Callable[[np.ndarray], tuple]] = None,
    max_steps: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Run ``n_episodes`` and return a list of per-episode records.

    Rewards are summed directly (the caller should pass an eval env with reward
    clipping *off* so returns are true game scores). ``q_fn`` optionally returns
    ``(mean_q, max_q)`` per step for overestimation diagnostics.
    """
    episodes: List[Dict[str, float]] = []
    for ep in range(n_episodes):
        seed = None if base_seed is None else base_seed + ep
        obs, _ = env.reset(seed=seed)
        done = False
        ep_return = 0.0
        ep_len = 0
        q_means: List[float] = []
        q_maxes: List[float] = []
        while not done:
            action = select_action(obs)
            if q_fn is not None:
                qm, qx = q_fn(obs)
                q_means.append(qm)
                q_maxes.append(qx)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += float(reward)
            ep_len += 1
            done = terminated or truncated
            if max_steps is not None and ep_len >= max_steps:
                break
        record = {"episode": ep, "return": ep_return, "length": ep_len}
        if q_means:
            record["mean_q"] = float(mean(q_means))
            record["max_q"] = float(max(q_maxes))
        episodes.append(record)
    return episodes


def bootstrap_ci(values, confidence: float = 0.95, n_boot: int = 10000,
                 seed: int = 0):
    """Percentile bootstrap CI for the mean. Returns (low, high).

    With <2 samples the CI is degenerate (equal to the single value / 0).
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, (1 - confidence) / 2 * 100))
    hi = float(np.percentile(boot_means, (1 + confidence) / 2 * 100))
    return lo, hi


def aggregate_metrics(episodes: List[Dict[str, float]]) -> Dict[str, float]:
    """Summary statistics over a list of episode records (incl. bootstrap 95% CI)."""
    returns = [e["return"] for e in episodes]
    lengths = [e["length"] for e in episodes]
    n = len(returns)
    ci_low, ci_high = bootstrap_ci(returns) if n else (0.0, 0.0)
    summary = {
        "n_episodes": n,
        "mean_return": float(mean(returns)) if n else 0.0,
        "std_return": float(pstdev(returns)) if n > 1 else 0.0,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "median_return": float(median(returns)) if n else 0.0,
        "min_return": float(min(returns)) if n else 0.0,
        "max_return": float(max(returns)) if n else 0.0,
        "best_return": float(max(returns)) if n else 0.0,
        "worst_return": float(min(returns)) if n else 0.0,
        "mean_length": float(mean(lengths)) if n else 0.0,
    }
    q_means = [e["mean_q"] for e in episodes if "mean_q" in e]
    if q_means:
        summary["mean_q"] = float(mean(q_means))
        summary["max_q"] = float(max(e["max_q"] for e in episodes if "max_q" in e))
    return summary


def save_episodes_csv(episodes: List[Dict[str, float]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not episodes:
        return
    fieldnames = sorted({k for e in episodes for k in e})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(episodes)


def save_metrics_json(metrics: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
