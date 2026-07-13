# Phoenix RL — Implementation Plan

Environment: **`ALE/Phoenix-v5`** · Two phases of the DQN family.

- **Phase 1:** DQN → Double DQN → Dueling Double DQN
- **Phase 2:** Dueling Double DQN → + Prioritized Experience Replay → + N-step

---

## 1. Current repository state

The working directory `c:\project\REL301m` started **empty** — no git repo, no
source, no dependency manifest. There was therefore nothing to reuse and no
legacy code to preserve; the whole pipeline is built from scratch with a clean,
extensible layout.

Host environment (detected):

| Item | Value |
| --- | --- |
| OS | Windows 11 Pro (26200) |
| GPU | NVIDIA RTX 3070 Ti, 8 GB, driver 560.94 (CUDA 12.x) |
| Chosen interpreter | Python 3.13.1 in a project-local `.venv` |
| torch | 2.6.0+cu124 (CUDA available: **yes**) |
| gymnasium | 1.3.0 |
| ale-py | 0.12.0 |
| numpy | 2.2.6 · opencv 5.0.0 |

## 2. Reusable components

None pre-existed. Everything below is written new but factored so that later
algorithms reuse earlier infrastructure rather than copy it.

## 3. Missing components (to build)

Environment factory, config system, replay buffers (uniform + prioritized),
N-step accumulator, Q-networks (Nature-CNN + dueling), a single DQN agent whose
behaviour is switched by config flags, training loop, evaluation/video, a random
baseline, a comparison/plotting script, an ablation runner, and a test suite.

## 4. Environment specification (from the Farama ALE docs)

- `ALE/Phoenix-v5`: default action space **Discrete(8)** (NOOP, FIRE, RIGHT,
  LEFT, DOWN, RIGHTFIRE, LEFTFIRE, DOWNFIRE); full space is Discrete(18).
- Raw observation `(210, 160, 3)` uint8; RAM and grayscale variants exist.
- **v5 defaults: `frameskip=4`, `repeat_action_probability=0.25`.** The built-in
  frameskip is the key hazard: we build the base env with `frameskip=1` and let
  `AtariPreprocessing(frame_skip=4)` own the single skip → **no double skip**.
- Preprocessing pipeline: grayscale → resize 84×84 → frame-skip 4 (max-pool last
  2 frames) → frame-stack 4 → obs `(4, 84, 84)` uint8.

## 5. Target architecture

```
configs/phoenix/*.yaml          # base + 6 experiment configs (extends/merge)
src/
  config.py                     # YAML load + deep-merge(extends) + CLI overrides
  envs/phoenix.py               # make_env: the single preprocessing pipeline
  utils/{device,seeding,logger,metadata}.py
  buffers/{replay_buffer,prioritized,nstep}.py
  networks/q_network.py         # NatureCNN QNetwork + DuelingQNetwork (auto flatten)
  agents/{random_agent,dqn_agent}.py   # one DQNAgent, behaviour via config flags
  train.py / evaluate.py / compare.py / random_baseline.py / ablation.py
tests/                          # pytest unit + smoke tests (CPU-only capable)
```

Data / control flow:

```
Phoenix env → Atari preprocessing → frame stack → (N-step accumulator) →
replay buffer (uniform | prioritized) → sample batch → Q-network (plain|dueling)
→ epsilon-greedy action / TD target (1-step|double, 1-step|n-step) →
Huber loss (×IS weights if PER) → optimizer step + grad clip →
periodic target sync → evaluation → metrics/CSV/TensorBoard + checkpoints
```

## 6. Task breakdown & order

| # | Task | Deliverable | Gate before next |
| --- | --- | --- | --- |
| 0.1 | Survey + this plan | plan doc | — |
| 1 | Env module + config | `envs/phoenix.py`, configs | env smoke test passes |
| 2 | Random agent | `random_agent.py`, `random_baseline.py` | runs 3–5 eps, metrics saved |
| 3 | Shared DQN infra | buffer, network, logger, checkpoint | unit tests pass |
| 4 | Vanilla DQN | `dqn_agent.py`, `train.py` | target unit test + smoke train |
| 5 | Double DQN | target-strategy flag | differential unit test |
| 6 | Dueling Double DQN | `DuelingQNetwork` | shape/gradient/aggregation test |
| 7 | Phase-1 comparison | `compare.py` + plots | script runs on demo runs |
| 8 | PER | `prioritized.py` (sum tree) | PER sampling/priority tests |
| 9 | N-step | `nstep.py` accumulator | hand-computed return tests |
| 10 | Ablation runner | `ablation.py`, metadata | dry-run lists 6 experiments |
| 11 | Eval / video | `evaluate.py` | video written from checkpoint |
| 12 | Full checks + report | reports | whole suite green |

**Discipline:** each task = analyse → check existing → implement → syntax check →
unit/smoke test → inspect result → fix → log. No full multi-million-frame runs
during development; only unit/smoke/short runs. Full training is exposed to the
user via explicit commands.

## 7. Technical risks & mitigations

| Risk | Mitigation |
| --- | --- |
| **Double frame-skip** (v5 skip 4 × wrapper skip 4) | base env `frameskip=1` + runtime assertion on `_frameskip` |
| Hard-coded action count / shapes | read `env.action_space.n`, infer CNN flatten via dummy tensor |
| Replay RAM blow-up (float32 / large capacity) | store uint8; document ≈5.6 GB per 100k for obs+next_obs; capacity is config |
| `terminated` vs `truncated` bootstrap bug | only `terminated` kills the bootstrap; `truncated` still bootstraps |
| PER priority = 0 / NaN | `p = |δ| + ε`, ε>0; clamp; IS weights normalized by max |
| N-step losing tail transitions | flush accumulator on terminated/truncated/reset |
| 8 GB VRAM | batch 32, model is tiny (~1.7M params); replay lives in CPU RAM |

## 8. Test plan

Unit: config merge, env smoke (shape/skip/seed/eval-isolation), replay
insert/wrap/sample/mask, CNN & dueling output shapes + aggregation + gradients,
epsilon schedule, greedy/random action, checkpoint save/load, target sync,
1-step vs double target (hand values), PER sampling bias + IS weights + priority
update, N-step return (hand values, n=1 equivalence, terminal/truncation flush).
Smoke: 2–20k-step training per algorithm asserting finite loss, changing params,
target updates, no NaN/Inf, checkpoint + eval run.

## 9. Evaluation plan

Greedy policy (no epsilon), separate env, N episodes, raw scores. Metrics: mean /
std / median / best / worst return, episode length, TD loss, mean/max Q, FPS,
wall-clock, and eval-return-vs-timestep for sample efficiency (AUC / steps-to-
threshold). Multi-seed supported (42, 123, 2026); smoke uses one seed.

## 10. Files to create / modify

All files are **new** (empty repo). Full concrete list is maintained in
`reports/PHOENIX_IMPLEMENTATION_LOG.md` and the final report's "Changes by File".
No existing files are modified or deleted.
