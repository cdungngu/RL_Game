"""Ablation-study runner: trains the whole ladder with consistent naming.

    1 random   2 dqn   3 double_dqn   4 dueling_double_dqn
    5 dueling_double_dqn_per          6 dueling_double_dqn_per_nstep

Usage:
    python -m src.ablation --dry-run                 # list planned experiments
    python -m src.ablation --smoke                   # quick correctness pass
    python -m src.ablation --seeds 42 123 2026 \
        --set training.total_timesteps=10000000      # full runs

Every experiment writes a run dir ``phoenix_<name>_seed<seed>/`` containing
config.yaml, metrics.csv, evaluation.csv, checkpoints/, summary.json and
runtime_metadata.json (random has no checkpoint — it does not learn).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List

from .config import load_config
from .agents.random_agent import RandomAgent
from .envs.phoenix import make_env_from_config
from .evaluation import aggregate_metrics, run_episodes, save_episodes_csv, save_metrics_json
from .train import train
from .utils.metadata import collect_metadata, finalize_metadata, save_metadata

# name -> config file (None means the random baseline)
EXPERIMENTS = {
    "random": None,
    "dqn": "configs/phoenix/dqn.yaml",
    "double_dqn": "configs/phoenix/double_dqn.yaml",
    "dueling_double_dqn": "configs/phoenix/dueling_double_dqn.yaml",
    "dueling_double_dqn_per": "configs/phoenix/dueling_double_dqn_per.yaml",
    "dueling_double_dqn_per_nstep": "configs/phoenix/dueling_double_dqn_per_nstep.yaml",
}

SMOKE_OVERRIDES = [
    "training.total_timesteps=3000", "algorithm.learning_starts=500",
    "algorithm.replay_capacity=5000", "algorithm.target_update_frequency=500",
    "training.log_interval=500", "training.checkpoint_interval=1500",
    "training.evaluation_interval=1500", "training.evaluation_episodes=2",
]


def run_random(base_config: str, seed: int, output_dir: str, episodes: int,
               overrides: List[str]) -> str:
    """Run the random baseline as a compare-compatible run directory."""
    cfg = load_config(base_config, overrides=(overrides or []) +
                      [f"training.seed={seed}", f"training.output_dir={output_dir}"])
    run_dir = os.path.join(output_dir, f"phoenix_random_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    metadata = collect_metadata(seed, "cpu")
    start = time.perf_counter()

    env = make_env_from_config(cfg, eval_mode=True)
    try:
        agent = RandomAgent(env.action_space)
        eps = run_episodes(env, agent.select_action, episodes, base_seed=seed + 10_000)
    finally:
        env.close()
    agg = aggregate_metrics(eps)

    save_episodes_csv(eps, os.path.join(run_dir, "episodes.csv"))
    # evaluation.csv with a single row at step 0 so compare can plot it.
    save_episodes_csv([{"step": 0, **agg}], os.path.join(run_dir, "evaluation.csv"))
    import yaml
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    metadata = finalize_metadata(metadata, start, time.perf_counter())
    save_metadata(metadata, os.path.join(run_dir, "runtime_metadata.json"))
    summary = {
        "algorithm": "random", "seed": seed, "total_timesteps": 0,
        "final_eval": {"step": 0, **agg}, "last_train_metrics": {},
        "runtime_seconds": metadata["total_runtime_seconds"],
    }
    save_metrics_json(summary, os.path.join(run_dir, "summary.json"))
    print(f"[ablation] random seed{seed}: mean_return={agg['mean_return']:.1f}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run the Phoenix ablation ladder")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS.keys()),
                        help=f"Subset of: {list(EXPERIMENTS.keys())}")
    parser.add_argument("--output-dir", default="outputs/phoenix")
    parser.add_argument("--set", nargs="*", default=None, help="Extra overrides key=value")
    parser.add_argument("--smoke", action="store_true", help="Short correctness budget")
    parser.add_argument("--random-episodes", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    overrides = list(args.set or [])
    if args.smoke:
        overrides = SMOKE_OVERRIDES + overrides

    plan = [(name, seed) for seed in args.seeds for name in args.experiments]
    print(f"[ablation] plan ({len(plan)} runs):")
    for name, seed in plan:
        print(f"    phoenix_{name}_seed{seed}")
    if args.dry_run:
        return

    base_config = EXPERIMENTS["dqn"]  # for env settings of the random run
    run_dirs = []
    for name, seed in plan:
        cfg_path = EXPERIMENTS[name]
        if cfg_path is None:
            run_dirs.append(run_random(base_config, seed, args.output_dir,
                                       args.random_episodes, overrides))
        else:
            cfg = load_config(cfg_path, overrides=overrides +
                              [f"training.seed={seed}", f"training.output_dir={args.output_dir}"])
            run_dirs.append(train(cfg, progress=not args.no_progress))

    print(f"[ablation] done. {len(run_dirs)} runs under {args.output_dir}")
    print("[ablation] compare with:  python -m src.compare --runs " + args.output_dir)


if __name__ == "__main__":
    main()
