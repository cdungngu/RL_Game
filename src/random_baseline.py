"""Random-agent baseline runner.

Usage:
    python -m src.random_baseline --config configs/phoenix/dqn.yaml \
        --episodes 5 --record-video

Outputs (under ``outputs/random_agent/`` by default):
    metrics.json   aggregate statistics
    episodes.csv   per-episode return / length
    videos/        optional recorded episode(s)
"""
from __future__ import annotations

import argparse
import os

from .config import load_config, resolve_seed
from .agents.random_agent import RandomAgent
from .envs.phoenix import make_env_from_config
from .evaluation import (
    aggregate_metrics,
    run_episodes,
    save_episodes_csv,
    save_metrics_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Random agent baseline for Phoenix")
    parser.add_argument("--config", default="configs/phoenix/dqn.yaml")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-episodes", type=int, default=1,
                        help="Record only the first K episodes as video.")
    parser.add_argument("--output-dir", default="outputs/random_agent")
    parser.add_argument("--set", nargs="*", default=None,
                        help="Config overrides, e.g. env.seed=123")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    seed = resolve_seed(cfg)
    os.makedirs(args.output_dir, exist_ok=True)
    video_dir = os.path.join(args.output_dir, "videos")

    trigger = (lambda ep: ep < args.video_episodes) if args.record_video else None
    env = make_env_from_config(
        cfg,
        eval_mode=True,  # raw scores, no reward clipping
        record_video=args.record_video,
        video_dir=video_dir if args.record_video else None,
        video_episode_trigger=trigger,
    )
    try:
        agent = RandomAgent(env.action_space)
        episodes = run_episodes(env, agent.select_action, args.episodes, base_seed=seed)
    finally:
        env.close()

    summary = aggregate_metrics(episodes)
    summary["agent"] = "random"
    summary["env_id"] = cfg.env.id
    summary["seed"] = seed

    save_episodes_csv(episodes, os.path.join(args.output_dir, "episodes.csv"))
    save_metrics_json(summary, os.path.join(args.output_dir, "metrics.json"))

    print(f"[random] episodes={summary['n_episodes']} "
          f"mean={summary['mean_return']:.1f} std={summary['std_return']:.1f} "
          f"min={summary['min_return']:.1f} max={summary['max_return']:.1f} "
          f"mean_len={summary['mean_length']:.0f}")
    print(f"[random] wrote {args.output_dir}/metrics.json, episodes.csv"
          + (", videos/" if args.record_video else ""))


if __name__ == "__main__":
    main()
