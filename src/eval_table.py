"""Build a reliable evaluation table across runs from their final checkpoints.

Unlike ``compare.py`` (which reads static training logs), this *re-runs* a
controlled greedy evaluation for every run so the reported numbers follow one
protocol: fixed eval seed, N episodes, raw game score, bootstrap 95% CI.

    python -m src.eval_table --runs outputs/phoenix --episodes 30 --eval-seed 100000

Output: ``<runs>/comparison/evaluation_table.{csv,md}``. Columns include
n_train_seeds, n_eval_episodes, eval_seed, mean, ci95, median, min, max, std.

Note: the random baseline is reported only as a **sanity check**, not a
performance reference.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List

import pandas as pd

from .config import load_config
from .agents.dqn_agent import DQNAgent
from .agents.random_agent import RandomAgent
from .envs.phoenix import make_env_from_config, env_spec_from_config
from .evaluation import aggregate_metrics, run_episodes
from .utils.device import resolve_device


def _discover(root: str) -> List[str]:
    runs = []
    for dirpath, _dirs, files in os.walk(root):
        if "summary.json" in files:
            runs.append(dirpath)
    return sorted(runs)


def _algorithm_of(run_dir: str) -> str:
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
        return json.load(fh).get("algorithm", os.path.basename(run_dir))


def _eval_one(run_dir: str, episodes: int, eval_seed: int) -> Dict:
    cfg_path = os.path.join(run_dir, "config.yaml")
    cfg = load_config(cfg_path)
    # Label from summary.json, not cfg: the random run reuses the dqn base config
    # (cfg.algorithm.name == "dqn") but is really the "random" experiment.
    algo = _algorithm_of(run_dir)
    device = resolve_device(cfg.training.device)
    spec = env_spec_from_config(cfg)
    env = make_env_from_config(cfg, eval_mode=True)

    ckpt = os.path.join(run_dir, "checkpoints", "final.pt")
    try:
        if algo == "random" or not os.path.exists(ckpt):
            agent = RandomAgent(env.action_space)
            eps = run_episodes(env, agent.select_action, episodes, base_seed=eval_seed)
            kind = "random (sanity check)"
        else:
            from .buffers.replay_buffer import ReplayBuffer
            dummy = ReplayBuffer(1, spec.obs_shape, device, seed=eval_seed)
            agent = DQNAgent(spec.obs_shape, spec.n_actions, cfg, device, dummy, seed=eval_seed)
            agent.load(ckpt, map_location=device)
            agent.online.eval()
            eps = run_episodes(env, agent.act_greedy, episodes, base_seed=eval_seed)
            kind = "greedy"
    finally:
        env.close()

    agg = aggregate_metrics(eps)
    return {"algorithm": algo, "policy": kind, "n_eval_episodes": agg["n_episodes"],
            "eval_seed": eval_seed, "mean": agg["mean_return"],
            "ci95_low": agg["ci95_low"], "ci95_high": agg["ci95_high"],
            "median": agg["median_return"], "min": agg["min_return"],
            "max": agg["max_return"], "std": agg["std_return"],
            "mean_length": agg["mean_length"], "run_dir": run_dir}


def main():
    parser = argparse.ArgumentParser(description="Reliable eval table across runs")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run_dirs = _discover(args.runs)
    if not run_dirs:
        raise SystemExit(f"No runs under {args.runs}")

    # Count train seeds per algorithm so the table states replication honestly.
    seeds_by_algo = defaultdict(set)
    for d in run_dirs:
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as fh:
            s = json.load(fh)
        seeds_by_algo[s.get("algorithm")].add(s.get("seed"))

    rows = []
    for d in run_dirs:
        print(f"[eval_table] evaluating {os.path.basename(d)} ...")
        row = _eval_one(d, args.episodes, args.eval_seed)
        row["n_train_seeds"] = len(seeds_by_algo[row["algorithm"]])
        rows.append(row)

    cols = ["algorithm", "policy", "n_train_seeds", "n_eval_episodes", "eval_seed",
            "mean", "ci95_low", "ci95_high", "median", "min", "max", "std", "mean_length"]
    df = pd.DataFrame(rows).sort_values("algorithm")[cols + ["run_dir"]]

    out_dir = args.out or os.path.join(args.runs, "comparison")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "evaluation_table.csv"), index=False)
    with open(os.path.join(out_dir, "evaluation_table.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Evaluation table (greedy, eval_seed={args.eval_seed}, "
                 f"{args.episodes} episodes/run)\n\n")
        fh.write(df[cols].to_markdown(index=False, floatfmt=".1f"))
        fh.write("\n\n*Random row is a sanity check, not a performance reference. "
                 "CI is a percentile bootstrap 95% CI of the mean.*\n")

    print(df[cols].to_string(index=False))
    print(f"[eval_table] wrote {out_dir}/evaluation_table.csv, evaluation_table.md")


if __name__ == "__main__":
    main()
