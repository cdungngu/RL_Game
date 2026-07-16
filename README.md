# Phoenix RL: final pipeline

This repository trains one final agent for `ALE/Phoenix-v5`:

- Dueling Double DQN
- Prioritized Experience Replay (PER)
- 3-step returns

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
```

## Train

The final configuration is the default command:

```powershell
.venv\Scripts\python -m src.train
```

For a short verification run:

```powershell
.venv\Scripts\python -m src.train --set training.total_timesteps=20000 algorithm.replay_capacity=20000
```

Resume a run:

```powershell
.venv\Scripts\python -m src.train --resume outputs/phoenix/phoenix_dueling_double_dqn_per_nstep3_seed2026/checkpoints/latest.pt
```

## Evaluate and record a demo

```powershell
.venv\Scripts\python -m src.evaluate `
  --checkpoint outputs/phoenix/phoenix_dueling_double_dqn_per_nstep3_seed2026/checkpoints/final.pt `
  --episodes 1 --record-video --per-step-csv
```

Evaluation writes metrics, per-episode results, optional step/Q logs, and MP4 videos next to the checkpoint (or to `--output-dir`).

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

## Structure

```text
configs/phoenix/dueling_double_dqn_per_nstep.yaml  final hyperparameters
src/train.py                                       training entrypoint
src/evaluate.py                                    greedy evaluation and MP4 demo
src/agents/                                        Dueling Double DQN agent
src/buffers/                                       PER, sum-tree, N-step accumulator
src/networks/                                      Dueling Nature-CNN Q-network
```
