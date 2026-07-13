"""Unified training entrypoint for every DQN variant.

    python -m src.train --config configs/phoenix/dqn.yaml
    python -m src.train --config configs/phoenix/dueling_double_dqn_per_nstep.yaml \
        --set training.total_timesteps=20000   # short smoke run

The same loop trains DQN, Double, Dueling-Double, +PER and +N-step; only the
config (and the lazily-built buffer / accumulator) changes.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Optional

import numpy as np
import yaml

from .config import load_config, resolve_seed
from .agents.dqn_agent import DQNAgent
from .envs.phoenix import make_env_from_config, env_spec_from_config
from .evaluation import aggregate_metrics, run_episodes, save_metrics_json
from .utils.device import resolve_device, device_info
from .utils.logger import MetricLogger
from .utils.metadata import collect_metadata, finalize_metadata, save_metadata
from .utils.schedules import linear_schedule
from .utils.seeding import seed_everything


# --------------------------------------------------------------------- builders
def build_replay_buffer(cfg, obs_shape, device, seed):
    """Uniform or prioritized buffer, chosen by config (lazy import)."""
    capacity = int(cfg.algorithm.replay_capacity)
    if cfg.get("per", {}).get("enabled", False):
        from .buffers.prioritized import PrioritizedReplayBuffer
        return PrioritizedReplayBuffer(
            capacity, obs_shape, device,
            alpha=float(cfg.per.alpha), seed=seed,
            priority_epsilon=float(cfg.per.priority_epsilon),
        )
    from .buffers.replay_buffer import ReplayBuffer
    return ReplayBuffer(capacity, obs_shape, device, seed=seed)


def build_nstep(cfg):
    """N-step accumulator if enabled, else None (1-step)."""
    if cfg.get("n_step", {}).get("enabled", False):
        from .buffers.nstep import NStepAccumulator
        return NStepAccumulator(n=int(cfg.n_step.n), gamma=float(cfg.algorithm.gamma))
    return None


def run_dir_for(cfg, seed) -> str:
    return os.path.join(cfg.training.output_dir, f"phoenix_{cfg.algorithm.name}_seed{seed}")


# --------------------------------------------------------------------- training
def train(cfg, run_dir: Optional[str] = None, progress: bool = True,
          resume: Optional[str] = None) -> str:
    seed = resolve_seed(cfg)
    seed_everything(seed)
    device = resolve_device(cfg.training.device)

    if resume and run_dir is None:
        # Checkpoints live in <run_dir>/checkpoints/.  Defaulting to their
        # parent keeps logs and subsequent checkpoints with the original run.
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(resume)))
    run_dir = run_dir or run_dir_for(cfg, seed)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Persist the fully-resolved config for reproducibility.
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    metadata = collect_metadata(seed, str(device))
    start_perf = time.perf_counter()

    spec = env_spec_from_config(cfg)
    env = make_env_from_config(cfg, eval_mode=False)
    eval_env = make_env_from_config(cfg, eval_mode=True)

    buffer = build_replay_buffer(cfg, spec.obs_shape, device, seed)
    nstep = build_nstep(cfg)
    agent = DQNAgent(spec.obs_shape, spec.n_actions, cfg, device, buffer, seed=seed)

    logger = MetricLogger(run_dir, run_name=cfg.algorithm.name, resume=bool(resume))
    eval_records = _read_eval_csv(os.path.join(run_dir, "evaluation.csv")) if resume else []

    total_timesteps = int(cfg.training.total_timesteps)
    learning_starts = int(cfg.algorithm.learning_starts)
    train_frequency = int(cfg.algorithm.train_frequency)
    target_update_frequency = int(cfg.algorithm.target_update_frequency)
    log_interval = int(cfg.training.log_interval)
    checkpoint_interval = int(cfg.training.checkpoint_interval)
    evaluation_interval = int(cfg.training.evaluation_interval)
    evaluation_episodes = int(cfg.training.evaluation_episodes)

    eps_start = float(cfg.exploration.epsilon_start)
    eps_end = float(cfg.exploration.epsilon_end)
    eps_decay = float(cfg.exploration.epsilon_decay_steps)
    per_enabled = agent.prioritized
    if per_enabled:
        beta_start = float(cfg.per.beta_start)
        beta_end = float(cfg.per.beta_end)
        beta_anneal = float(cfg.per.beta_anneal_steps)

    start_step = 0
    if resume:
        state = agent.load(resume, map_location=device)
        checkpoint_algorithm = state.get("algorithm")
        if checkpoint_algorithm and checkpoint_algorithm != cfg.algorithm.name:
            raise ValueError(
                f"Checkpoint algorithm {checkpoint_algorithm!r} does not match "
                f"config algorithm {cfg.algorithm.name!r}."
            )
        start_step = int(state.get("global_step", 0))
        if not 0 <= start_step < total_timesteps:
            raise ValueError(
                f"Checkpoint step {start_step} must be less than total_timesteps "
                f"({total_timesteps})."
            )

    print(f"[train] {cfg.algorithm.name} | device={device_info(device)} | "
          f"actions={spec.n_actions} | obs={spec.obs_shape} | steps={total_timesteps}"
          + (f" | resuming at step={start_step}" if resume else ""))

    obs, _ = env.reset(seed=seed)
    episode_returns, episode_lengths = [], []
    last_metrics = {}
    last_log_time = time.perf_counter()
    last_log_step = start_step

    iterator = range(start_step + 1, total_timesteps + 1)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, dynamic_ncols=True)
        except Exception:
            pass

    for global_step in iterator:
        epsilon = linear_schedule(global_step, eps_start, eps_end, eps_decay)
        action = agent.select_action(obs, epsilon)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # Route the transition through the N-step accumulator (or directly).
        if nstep is not None:
            for tr in nstep.push(obs, action, reward, next_obs, terminated, truncated):
                buffer.add(*tr)
            if terminated or truncated:
                for tr in nstep.flush():
                    buffer.add(*tr)
        else:
            buffer.add(obs, action, float(reward), next_obs, terminated, truncated)

        obs = next_obs

        if terminated or truncated:
            ep = info.get("episode")
            if ep is not None:
                episode_returns.append(float(ep["r"]))
                episode_lengths.append(int(ep["l"]))
                logger.log_scalars(global_step, {
                    "train/episodic_return": float(ep["r"]),
                    "train/episodic_length": int(ep["l"]),
                    "train/epsilon": epsilon,
                })
            obs, _ = env.reset()

        # Learn.
        if global_step > learning_starts and global_step % train_frequency == 0:
            beta = (linear_schedule(global_step, beta_start, beta_end, beta_anneal)
                    if per_enabled else None)
            metrics = agent.train_step(beta=beta)
            if metrics is not None:
                last_metrics = metrics
                if per_enabled:
                    last_metrics["per/beta"] = beta

        # Hard target sync.
        if global_step % target_update_frequency == 0:
            agent.update_target()

        # Periodic scalar logging.
        if global_step % log_interval == 0 and last_metrics:
            now = time.perf_counter()
            fps = (global_step - last_log_step) / max(now - last_log_time, 1e-8)
            last_log_time, last_log_step = now, global_step
            recent_return = float(np.mean(episode_returns[-20:])) if episode_returns else None
            logger.log_scalars(global_step, {
                "train/loss": last_metrics.get("loss"),
                "train/mean_q": last_metrics.get("mean_q"),
                "train/max_q": last_metrics.get("max_q"),
                "train/mean_td_error": last_metrics.get("mean_td_error"),
                "train/epsilon": epsilon,
                "train/replay_size": len(buffer),
                "train/fps": fps,
                "train/lr": agent.optimizer.param_groups[0]["lr"],
                "train/recent_return_mean": recent_return,
                **({"per/beta": last_metrics.get("per/beta")} if per_enabled else {}),
            })

        # Evaluation.
        if evaluation_interval > 0 and global_step % evaluation_interval == 0 \
                and global_step > learning_starts:
            eval_summary = evaluate_agent(agent, eval_env, evaluation_episodes, seed)
            eval_records.append({"step": global_step, **eval_summary})
            logger.log_scalars(global_step, {
                "eval/mean_return": eval_summary["mean_return"],
                "eval/std_return": eval_summary["std_return"],
                "eval/best_return": eval_summary["best_return"],
            })

        # Checkpoint (latest, overwritten).
        if global_step % checkpoint_interval == 0:
            agent.save(os.path.join(ckpt_dir, "latest.pt"),
                       extra={"global_step": global_step, "algorithm": cfg.algorithm.name})
            logger.flush()

    # Final artifacts.
    agent.save(os.path.join(ckpt_dir, "final.pt"),
               extra={"global_step": total_timesteps, "algorithm": cfg.algorithm.name})
    _write_eval_csv(eval_records, os.path.join(run_dir, "evaluation.csv"))

    end_perf = time.perf_counter()
    metadata = finalize_metadata(metadata, start_perf, end_perf)
    save_metadata(metadata, os.path.join(run_dir, "runtime_metadata.json"))

    summary = {
        "algorithm": cfg.algorithm.name,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "train_episodes": len(episode_returns),
        "train_return_mean": float(np.mean(episode_returns)) if episode_returns else None,
        "train_return_best": float(np.max(episode_returns)) if episode_returns else None,
        "final_eval": eval_records[-1] if eval_records else None,
        "last_train_metrics": last_metrics,
        "runtime_seconds": metadata["total_runtime_seconds"],
    }
    save_metrics_json(summary, os.path.join(run_dir, "summary.json"))
    logger.close()
    env.close()
    eval_env.close()
    print(f"[train] done -> {run_dir}")
    return run_dir


def evaluate_agent(agent, eval_env, n_episodes, seed):
    episodes = run_episodes(
        eval_env,
        select_action=agent.act_greedy,
        n_episodes=n_episodes,
        base_seed=seed + 10_000,
        q_fn=agent.q_stats,
    )
    return aggregate_metrics(episodes)


def _write_eval_csv(records, path):
    import csv
    if not records:
        return
    fieldnames = sorted({k for r in records for k in r})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _read_eval_csv(path):
    """Load prior periodic evaluations so a resumed run preserves its history."""
    import csv
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {key: (int(value) if key == "step" else float(value))
             for key, value in row.items() if value not in (None, "")}
            for row in csv.DictReader(fh)
        ]


def main():
    parser = argparse.ArgumentParser(description="Train a DQN-family agent on Phoenix")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=None, help="Overrides key=value")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume", default=None,
                        help="Checkpoint to continue from (model and optimizer state).")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    train(cfg, run_dir=args.run_dir, progress=not args.no_progress, resume=args.resume)


if __name__ == "__main__":
    main()
