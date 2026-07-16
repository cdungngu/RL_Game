"""Evaluate a trained checkpoint: greedy rollout, metrics, optional video and
per-step action/Q CSV.

    python -m src.evaluate --checkpoint outputs/phoenix/phoenix_dueling_double_dqn_per_nstep3_seed2026/checkpoints/final.pt \
        --episodes 10 --record-video

The config is needed to rebuild the *identical* preprocessing; if omitted we fall
back to the ``config.yaml`` saved next to the checkpoint's run directory.
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Optional


from .config import load_config, resolve_seed
from .agents.dqn_agent import DQNAgent
from .envs.phoenix import make_env_from_config, env_spec_from_config
from .evaluation import aggregate_metrics, run_episodes, save_metrics_json
from .utils.device import resolve_device


def _default_config_for(checkpoint: str) -> Optional[str]:
    # checkpoints live at <run_dir>/checkpoints/<file>.pt
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint)))
    candidate = os.path.join(run_dir, "config.yaml")
    return candidate if os.path.exists(candidate) else None


def evaluate(checkpoint: str, config: Optional[str], episodes: int,
             record_video: bool, output_dir: Optional[str],
             per_step_csv: bool, seed_override: Optional[int]) -> dict:
    config = config or _default_config_for(checkpoint)
    if config is None:
        raise SystemExit("No --config given and no config.yaml beside the checkpoint.")
    cfg = load_config(config)
    seed = seed_override if seed_override is not None else resolve_seed(cfg)
    device = resolve_device(cfg.training.device)

    spec = env_spec_from_config(cfg)
    output_dir = output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(checkpoint))), "evaluation")
    os.makedirs(output_dir, exist_ok=True)
    video_dir = os.path.join(output_dir, "videos")

    trigger = (lambda ep: True) if record_video else None
    env = make_env_from_config(cfg, eval_mode=True, record_video=record_video,
                               video_dir=video_dir if record_video else None,
                               video_episode_trigger=trigger)

    # Build the agent shell (buffer unused at eval) and load weights.
    from .buffers.prioritized import PrioritizedReplayBuffer
    dummy_buf = PrioritizedReplayBuffer(1, spec.obs_shape, device, alpha=float(cfg.per.alpha),
                                        seed=seed, priority_epsilon=float(cfg.per.priority_epsilon))
    agent = DQNAgent(spec.obs_shape, spec.n_actions, cfg, device, dummy_buf, seed=seed)
    agent.load(checkpoint, map_location=device)
    agent.online.eval()

    step_rows = []

    def act_and_log(obs):
        action = agent.act_greedy(obs)
        if per_step_csv:
            qm, qx = agent.q_stats(obs)
            step_rows.append({"action": action, "q_mean": qm, "q_max": qx})
        return action

    try:
        eps = run_episodes(env, act_and_log, episodes, base_seed=seed + 10_000,
                           q_fn=agent.q_stats)
    finally:
        env.close()

    summary = aggregate_metrics(eps)
    summary.update({"checkpoint": checkpoint, "algorithm": cfg.algorithm.name,
                    "seed": seed, "greedy": True})
    save_metrics_json(summary, os.path.join(output_dir, "eval_metrics.json"))

    # Per-episode CSV.
    with open(os.path.join(output_dir, "eval_episodes.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for e in eps for k in e}))
        w.writeheader()
        w.writerows(eps)

    if per_step_csv and step_rows:
        with open(os.path.join(output_dir, "eval_steps.csv"), "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["action", "q_mean", "q_max"])
            w.writeheader()
            w.writerows(step_rows)

    print(f"[eval] {cfg.algorithm.name}: episodes={episodes} "
          f"mean={summary['mean_return']:.1f} std={summary['std_return']:.1f} "
          f"best={summary['best_return']:.1f}"
          + (f" mean_q={summary.get('mean_q', float('nan')):.3f}" if 'mean_q' in summary else ""))
    print(f"[eval] wrote {output_dir}/eval_metrics.json"
          + (", videos/" if record_video else ""))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Phoenix DQN checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--per-step-csv", action="store_true",
                        help="Write frame/action/Q per-step CSV.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    evaluate(args.checkpoint, args.config, args.episodes, args.record_video,
             args.output_dir, args.per_step_csv, args.seed)


if __name__ == "__main__":
    main()
