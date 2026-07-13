# Phoenix DQN — DQN → Double → Dueling → PER → N-step

A clean, tested Reinforcement-Learning pipeline for **`ALE/Phoenix-v5`** covering
the DQN family in two phases:

- **Phase 1:** DQN → Double DQN → Dueling Double DQN
- **Phase 2:** Dueling Double DQN → + Prioritized Experience Replay → + N-step

One environment factory, one configurable agent, and per-algorithm YAML configs
guarantee a fair comparison (identical preprocessing, budget, seeds).

## Setup

```bash
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
```

Verified stack: Python 3.13, torch 2.6+cu124 (CUDA), gymnasium 1.3, ale-py 0.12.

## Tests

```bash
.venv\Scripts\python -m pytest -q
```

## Train (single algorithm)

```bash
python -m src.train --config configs/phoenix/dqn.yaml
python -m src.train --config configs/phoenix/double_dqn.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn_per.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn_per_nstep.yaml
```

Resume an interrupted run from its latest checkpoint (the step count and model/
optimizer state are restored):

```bash
python -m src.train --config configs/phoenix/dqn.yaml \
    --resume outputs/phoenix/phoenix_dqn_seed42/checkpoints/latest.pt
```

Replay memory and the live Atari environment are intentionally not serialized:
the resumed run begins with a fresh replay buffer, while keeping the learned
weights and schedules at the checkpoint step.

Override anything from the CLI, e.g. a short smoke run:

```bash
python -m src.train --config configs/phoenix/dqn.yaml \
    --set training.total_timesteps=20000 algorithm.replay_capacity=20000
```

## Random baseline

```bash
python -m src.random_baseline --config configs/phoenix/dqn.yaml --episodes 10 --record-video
```

## Ablation ladder (all six, multi-seed)

```bash
python -m src.ablation --dry-run                       # preview
python -m src.ablation --smoke                         # quick correctness pass
python -m src.ablation --seeds 42 123 2026             # full study
```

## Evaluate a checkpoint (greedy) + video

```bash
python -m src.evaluate \
    --checkpoint outputs/phoenix/phoenix_dqn_seed42/checkpoints/final.pt \
    --episodes 10 --record-video --per-step-csv
```

## Compare runs + reliable eval table

```bash
python -m src.compare    --runs outputs/phoenix                       # training-log table + plots
python -m src.eval_table --runs outputs/phoenix --episodes 30 --eval-seed 100000  # greedy eval, bootstrap 95% CI
```

## Budget units & checkpoints

- `total_timesteps` and all `*_steps` / `*_frequency` / `*_interval` are **environment
  steps** (agent decisions **after** `frame_skip=4`). 10M env steps ≈ 40M ALE frames.
- `--resume CHECKPOINT` restores the model, optimizer and training step, then
  continues the epsilon/PER schedules from that step. Replay memory, RNG and
  the live N-step/environment state are not serialized, so the resumed segment
  begins with a fresh buffer.

## Layout

```
configs/phoenix/     base + 6 experiment configs
src/config.py        YAML load + extends-merge + CLI overrides
src/envs/phoenix.py  the single Atari preprocessing pipeline (no double frameskip)
src/networks/        Nature-CNN QNetwork + DuelingQNetwork
src/buffers/         uniform + prioritized (sum tree) + n-step accumulator
src/agents/          random + configurable DQN agent
src/train.py src/evaluate.py src/compare.py src/ablation.py src/random_baseline.py
tests/               pytest unit + smoke tests
docs/ reports/       plan, log, final report
```

See `docs/PHOENIX_IMPLEMENTATION_PLAN.md` and
`reports/PHOENIX_RL_IMPLEMENTATION_REPORT.md`.
