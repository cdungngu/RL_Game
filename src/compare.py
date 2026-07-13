"""Fair comparison across experiment runs.

    python -m src.compare --runs outputs/phoenix
    python -m src.compare --run-dirs outputs/phoenix/phoenix_dqn_seed42 ...

Discovers run directories (any folder containing ``summary.json``), groups them
by algorithm, aggregates across seeds where available, and writes a results
table (CSV + Markdown) plus learning-curve figures to ``<out>/comparison/``.

Metrics reported: mean/std/median/best/worst eval return, episode length, mean
TD loss, mean/max Q, FPS, wall-clock, and a sample-efficiency proxy (area under
the eval-return-vs-step curve). All runs are only comparable because they share
env/preprocessing/budget/seed conventions enforced by the config system.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colorblind-safe categorical palette (Wong 2011), applied consistently so a
# given algorithm keeps its colour across every figure.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def discover_runs(root: str) -> List[str]:
    runs = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "summary.json" in filenames:
            runs.append(dirpath)
    return sorted(runs)


def load_run(run_dir: str) -> Optional[Dict]:
    try:
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
    except FileNotFoundError:
        return None
    metrics = _safe_csv(os.path.join(run_dir, "metrics.csv"))
    evaluation = _safe_csv(os.path.join(run_dir, "evaluation.csv"))
    meta = {}
    meta_path = os.path.join(run_dir, "runtime_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    return {"dir": run_dir, "summary": summary, "metrics": metrics,
            "evaluation": evaluation, "meta": meta,
            "algorithm": summary.get("algorithm", os.path.basename(run_dir)),
            "seed": summary.get("seed")}


def _safe_csv(path: str) -> Optional[pd.DataFrame]:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _series(df: Optional[pd.DataFrame], col: str):
    """Return (step, value) arrays for a metric column, NaNs dropped."""
    if df is None or col not in df.columns or "step" not in df.columns:
        return None, None
    sub = df[["step", col]].dropna()
    if sub.empty:
        return None, None
    return sub["step"].to_numpy(), sub[col].to_numpy()


def _auc(x, y):
    if x is None or len(x) < 2:
        return None
    trapz = getattr(np, "trapezoid", np.trapz)  # numpy>=2 renamed trapz
    return float(trapz(y, x))


# ----------------------------------------------------------------- table
def build_table(runs: List[Dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        s = run["summary"]
        final_eval = s.get("final_eval") or {}
        last = s.get("last_train_metrics") or {}
        ev_step, ev_val = _series(run["evaluation"], "mean_return")
        _, fps = _series(run["metrics"], "train/fps")
        rows.append({
            "algorithm": run["algorithm"],
            "seed": run["seed"],
            "train_steps": s.get("total_timesteps"),
            "eval_mean": final_eval.get("mean_return"),
            "eval_std": final_eval.get("std_return"),
            "eval_median": final_eval.get("median_return"),
            "best_return": final_eval.get("best_return"),
            "worst_return": final_eval.get("worst_return"),
            "eval_len": final_eval.get("mean_length"),
            "mean_q": last.get("mean_q"),
            "max_q": last.get("max_q"),
            "td_loss": last.get("loss"),
            "eval_auc": _auc(ev_step, ev_val),
            "fps": float(np.mean(fps)) if fps is not None else None,
            "runtime_s": s.get("runtime_seconds"),
        })
    return pd.DataFrame(rows)


def aggregate_by_algorithm(table: pd.DataFrame) -> pd.DataFrame:
    numeric = table.drop(columns=["seed"]).groupby("algorithm")
    agg = numeric.agg(["mean", "std", "count"])
    agg.columns = [f"{c}_{stat}" for c, stat in agg.columns]
    return agg.reset_index()


# ----------------------------------------------------------------- plots
def _color_map(algos):
    return {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(sorted(set(algos)))}


def _smooth(y, window=20):
    if len(y) < 2:
        return y
    w = min(window, len(y))
    return pd.Series(y).rolling(w, min_periods=1).mean().to_numpy()


def plot_metric(runs, col, title, ylabel, out_path, smooth=False, source="metrics"):
    cmap = _color_map([r["algorithm"] for r in runs])
    plt.figure(figsize=(8, 5))
    plotted = False
    for run in runs:
        df = run[source]
        x, y = _series(df, col)
        if x is None:
            continue
        if smooth:
            y = _smooth(y)
        label = f"{run['algorithm']} (s{run['seed']})"
        plt.plot(x, y, color=cmap[run["algorithm"]], alpha=0.85, linewidth=1.5, label=label)
        plotted = True
    if not plotted:
        plt.close()
        return False
    plt.title(title)
    plt.xlabel("Environment steps")
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return True


def plot_eval_with_bands(runs, out_path):
    """Eval return vs step; mean±std band across seeds per algorithm when >1 seed."""
    by_algo = defaultdict(list)
    for run in runs:
        x, y = _series(run["evaluation"], "mean_return")
        if x is not None:
            by_algo[run["algorithm"]].append((x, y))
    if not by_algo:
        return False
    cmap = _color_map(by_algo.keys())
    plt.figure(figsize=(8, 5))
    for algo, series in by_algo.items():
        if len(series) == 1:
            x, y = series[0]
            plt.plot(x, y, color=cmap[algo], marker="o", markersize=3, label=algo)
        else:
            # Align on the common step grid (evals share intervals).
            common = sorted(set(series[0][0]).intersection(*[set(s[0]) for s in series[1:]]))
            if not common:
                for x, y in series:
                    plt.plot(x, y, color=cmap[algo], alpha=0.5)
                continue
            common = np.array(common)
            mat = np.array([[y[np.where(x == c)[0][0]] for c in common] for x, y in series])
            mean, std = mat.mean(0), mat.std(0)
            plt.plot(common, mean, color=cmap[algo], label=f"{algo} (n={len(series)})")
            plt.fill_between(common, mean - std, mean + std, color=cmap[algo], alpha=0.2)
    plt.title("Evaluation return vs environment steps")
    plt.xlabel("Environment steps")
    plt.ylabel("Eval mean return")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return True


def make_all_plots(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    made = []
    specs = [
        ("train/episodic_return", "Training episodic return", "Return", "train_return.png", False),
        ("train/episodic_return", "Training episodic return (smoothed)", "Return", "train_return_smoothed.png", True),
        ("train/loss", "TD loss", "Huber loss", "td_loss.png", False),
        ("train/mean_q", "Mean predicted Q-value", "Mean Q", "mean_q.png", False),
        ("train/episodic_length", "Episode length", "Steps", "episode_length.png", True),
    ]
    for col, title, ylabel, fname, smooth in specs:
        if plot_metric(runs, col, title, ylabel, os.path.join(out_dir, fname), smooth=smooth):
            made.append(fname)
    if plot_eval_with_bands(runs, os.path.join(out_dir, "eval_return.png")):
        made.append("eval_return.png")
    return made


# ----------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Compare Phoenix DQN experiment runs")
    parser.add_argument("--runs", default=None, help="Root dir to search for runs")
    parser.add_argument("--run-dirs", nargs="*", default=None, help="Explicit run dirs")
    parser.add_argument("--out", default=None, help="Output dir (default <runs>/comparison)")
    args = parser.parse_args()

    if args.run_dirs:
        run_dirs = args.run_dirs
    elif args.runs:
        run_dirs = discover_runs(args.runs)
    else:
        raise SystemExit("Provide --runs <dir> or --run-dirs <dir...>")

    runs = [r for r in (load_run(d) for d in run_dirs) if r is not None]
    if not runs:
        raise SystemExit("No runs with summary.json found.")

    out_dir = args.out or os.path.join(args.runs or ".", "comparison")
    os.makedirs(out_dir, exist_ok=True)

    table = build_table(runs)
    table = table.sort_values(["algorithm", "seed"]).reset_index(drop=True)
    table.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as fh:
        fh.write("# Phoenix comparison\n\n")
        fh.write(table.to_markdown(index=False, floatfmt=".2f"))
        fh.write("\n\n## Aggregated by algorithm (mean across seeds)\n\n")
        fh.write(aggregate_by_algorithm(table).to_markdown(index=False, floatfmt=".2f"))
        fh.write("\n")

    figs = make_all_plots(runs, out_dir)

    print(f"[compare] {len(runs)} run(s) across "
          f"{table['algorithm'].nunique()} algorithm(s)")
    print(table.to_string(index=False))
    print(f"[compare] wrote {out_dir}/results.csv, results.md and {len(figs)} figure(s): {figs}")


if __name__ == "__main__":
    main()
