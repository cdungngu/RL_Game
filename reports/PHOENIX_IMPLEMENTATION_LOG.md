# Phoenix RL — Implementation Log

Chronological log; one section per sub-task. Updated as work proceeds.

---

## Task 0.1 — Repository survey & plan

**Status: Completed**

### Analysis
Working dir `c:\project\REL301m` was empty (no git, no source, no deps). Host has
an RTX 3070 Ti (8 GB) with CUDA 12.x driver. Python 3.13.1 chosen over the
system 3.8 for modern gymnasium/ale-py/torch support.

### Changes
- Created `.venv` (Python 3.13.1). Installed torch 2.6.0+cu124 (CUDA works),
  gymnasium 1.3.0, ale-py 0.12.0, opencv 5.0.0, numpy 2.2.6, tensorboard,
  matplotlib, pandas, imageio(+ffmpeg), tqdm, pytest.
- `requirements.txt`, `.gitignore`.
- `docs/PHOENIX_IMPLEMENTATION_PLAN.md`.
- Config system `src/config.py` (+ `configs/phoenix/*.yaml`), utils
  (`device`, `seeding`, `logger`, `metadata`), env factory `src/envs/phoenix.py`.

### Tests
- Full-stack import + `make_env()` build: obs `(4,84,84)` uint8, 8 actions,
  base `_frameskip=1` (no double skip), term/trunc are `bool`. PASS.
- Config load with `extends` + CLI overrides + scalar parsing. PASS.

### Issues
None.

### Decision
Proceed to Task 1 (env smoke test suite).

---

## Task 1 — Phoenix environment module

**Status: Completed**

### Analysis
Need one canonical preprocessing pipeline. Main hazard: v5 built-in frameskip=4
plus AtariPreprocessing skip would double to 16.

### Changes
- `src/envs/phoenix.py`: `make_env`, `make_env_from_config`, `env_spec_from_config`.
  Base env `frameskip=1` + `AtariPreprocessing(frame_skip=4)` + `FrameStackObservation(4)`
  + `RecordEpisodeStatistics` (raw score) + optional `TransformReward(sign)` (train only)
  + optional `RecordVideo`. Runtime assert on `_frameskip==1`.
- `configs/phoenix/{base,dqn,double_dqn,dueling_double_dqn,dueling_double_dqn_per,
  dueling_double_dqn_per_nstep}.yaml`.

### Tests
`tests/test_env.py` — 7 tests: create/reset, step types & shape, action count read
from env, no double frameskip, same-seed reproducible reset, eval env isolation,
reward clip train-only. **7 passed in 1.43s.**

### Issues
None.

### Decision
Proceed to Task 2.

---

## Task 2 — Random agent baseline

**Status: Completed**

### Changes
- `src/agents/random_agent.py`, `src/evaluation.py` (shared `run_episodes`,
  `aggregate_metrics`, CSV/JSON savers), `src/random_baseline.py` CLI.

### Tests
`python -m src.random_baseline --config configs/phoenix/dqn.yaml --episodes 3
--record-video`: mean return 393.3 (min 280 / max 460), wrote `metrics.json`,
`episodes.csv`, and `videos/rl-video-episode-0.mp4`.

### Issues
- RecordVideo raised `DependencyNotInstalled: MoviePy`. Fixed by
  `pip install moviepy` (added to requirements).

### Decision
Proceed to Task 3.

---

## Task 3 — Shared DQN infrastructure

**Status: Completed**

### Changes
- `src/networks/q_network.py`: `NatureCNN` (flatten dim inferred via dummy),
  `QNetwork`, `DuelingQNetwork` (Q=V+A-mean_a A), `build_q_network` factory.
  uint8→float/255 scaling inside the network.
- `src/buffers/replay_buffer.py`: uniform buffer, uint8 storage, circular index,
  `terminated` as bootstrap mask (truncated bootstraps), returns unified `Batch`.
- `src/utils/schedules.py` (linear epsilon/beta), `src/utils/checkpoint.py`.
- `src/agents/dqn_agent.py`: online/target nets, epsilon-greedy, `compute_target`
  (general: double flag + gamma^n), Huber×IS-weight loss, grad clip, target sync,
  save/load. Target computed under no_grad; target net never in optimizer.

### Tests
`test_network.py` (7), `test_replay_buffer.py` (4), `test_schedules.py` (4),
`test_checkpoint.py` (4: target sync starts/diverges/resyncs, params change,
save/load roundtrip incl. greedy-action agreement, no-NaN). **All pass.**

### Issues
- Dueling advantage-grad test: summing Q over all actions cancels centered
  advantage → advantage grad legitimately 0. Fixed test to use an asymmetric loss.
- `linear_schedule` float rounding at endpoints → short-circuit endpoints.

### Decision
Proceed to Task 4.

---

## Task 4 — Vanilla DQN + trainer

**Status: Completed**

### Changes
- `src/train.py`: unified loop (epsilon-greedy rollout, replay, train every
  `train_frequency`, hard target sync, periodic log/eval/checkpoint), writes
  `config.yaml`, `metrics.csv`, `evaluation.csv`, `summary.json`,
  `runtime_metadata.json`, TensorBoard, checkpoints. Lazy buffer/n-step builders
  so PER/N-step plug in later without touching the loop.

### Tests
`test_dqn_targets.py` — hand-computed vanilla target `y=r+γ·max Q_target`,
terminal masking `y=r`, n-step exponent `γ^3`, no-grad target. Smoke train
(4000 steps, cuda) 13.2s: loss 0.004 finite, eval ran, checkpoints + all
artifacts written, no NaN.

### Decision
Proceed to Task 5.

---

## Task 5 — Double DQN

**Status: Completed**

### Analysis / Changes
No new trainer: `compute_target` already branches on `algorithm.double_dqn`.
Action selected by online net, evaluated by target net.

### Tests
`test_dqn_targets.py`: double target `y=r+γ·Q_target[argmax Q_online]` (0.3 not
max 0.7), and vanilla≠double when argmaxes differ. Smoke train (2500 steps):
loss 0.0124 finite. **Pass.**

### Decision
Proceed to Task 6.

---

## Task 6 — Dueling Double DQN

**Status: Completed**

### Changes
`DuelingQNetwork` selected by `algorithm.dueling`; shares encoder; value `[B,1]`,
advantage `[B,A]`; aggregation subtracts per-sample mean advantage over actions.

### Tests
`test_network.py`: output/value/advantage shapes, aggregation (mean over actions
of Q−V ≈ 0), gradients reach both streams. Smoke train (2500 steps): loss 0.0095
finite. Full suite: **32 passed.**

### Decision
Proceed to Task 7.

---

## Task 7 — Phase-1 comparison script

**Status: Completed**

### Changes
`src/compare.py`: discovers run dirs (any with `summary.json`), builds a
results table (CSV + Markdown), aggregates across seeds, and renders 6 figures
(train return, smoothed return, TD loss, mean Q, episode length, eval-return band).
Colorblind-safe palette; sample-efficiency via eval-return AUC (`np.trapezoid`).

### Tests
Ran on the 3 Phase-1 smoke runs: printed table, wrote `results.csv/md` + 6 PNGs.
AUC correctly `NaN` when <2 eval points. Needed `tabulate` (added to reqs).

### Decision
Proceed to Task 8.

---

## Task 8 — Prioritized Experience Replay

**Status: Completed**

### Changes
- `src/buffers/sum_tree.py`: array sum tree, O(log N) `find_prefixsum_idx`.
- `src/buffers/prioritized.py`: subclasses uniform buffer; stores `p^alpha` in the
  tree; stratified proportional sampling; IS weights `(N·P)^-beta` normalised by
  batch max; new transitions get running max priority; `update_priorities` floors
  at epsilon. Agent already passes `|delta|+eps` and applies IS weights.
- Trainer already anneals beta and calls `update_priorities` when PER on.

### Tests
`test_per.py` (8): sum-tree total/find/update, high-priority sampled more,
valid indices, weights in (0,1] normalised, beta spread, priority update never
zero, new=max priority, wrap-around consistency. Smoke train (Dueling Double
+ PER) end-to-end: beta annealed 0.4006→0.4015, loss finite. **All pass.**

### Decision
Proceed to Task 9.

---

## Task 9 — N-step learning

**Status: Completed**

### Changes
`src/buffers/nstep.py`: per-episode accumulator; emits
`(s_t, a_t, R^(n), s_{t+n}, terminated_n, truncated_n, n_actual)`; stops early on
terminal; `truncated` keeps bootstrap mask off; `flush()` drains the tail. Trainer
routes transitions through it when enabled. Agent's `gamma**n_steps` already
consumes `n_actual`.

### Tests
`test_nstep.py` (8): 3-step hand value 5.23, n=1 == one-step, terminal at n,
episode shorter than n, truncation mask, flush empties, next-state = t+n,
4-step discounts. Full stack (Dueling+Double+PER+N-step) smoke: loss finite,
no NaN.

### Issues
- Test tuple-index mistake (`steps` is index 6, not 5). Fixed tests; accumulator
  logic was correct.

### Decision
Proceed to Task 10.

---

## Task 10 — Ablation runner

**Status: Completed**

### Changes
`src/ablation.py`: runs the 6-rung ladder × seeds with consistent
`phoenix_<name>_seed<seed>` naming, `--dry-run`, `--smoke`, `--seeds`, `--set`.
Random baseline written as a compare-compatible run dir (summary.json,
evaluation.csv, config.yaml, runtime_metadata.json; no checkpoint — it doesn't
learn).

### Tests
`--dry-run` listed 6 experiments. Full `--smoke` ran all 6 end-to-end on GPU;
`compare` then produced results.csv/md + 6 PNGs. (Smoke numbers: random eval
mean 1050 > undertrained DQNs 70–190 — expected at 3000 steps, correctness only.)

### Decision
Proceed to Task 11.

---

## Task 11 — Evaluation / video / demo

**Status: Completed**

### Changes
`src/evaluate.py`: loads a checkpoint (config auto-discovered beside it), greedy
rollout (no epsilon), writes `eval_metrics.json`, `eval_episodes.csv`, optional
`eval_steps.csv` (action/q_mean/q_max) and per-episode MP4s.

### Tests
Evaluated the DQN smoke checkpoint (3 eps): mean 66.7, best 80, mean_q 0.527,
3 videos written. **Works.**

### Decision
Proceed to Task 12.

---

## Task 12 — Full checks & report

**Status: Completed**

### Static checks
`compileall` OK; import check OK; `ruff check --select F,E9` → fixed 6 unused
imports, now clean. Scan confirms no hard-coded action count (only conv
`kernel_size=8`); action count read from `env.action_space.n`.

### Tests
Full suite **48 passed** (env 7, network 7, replay 4, schedules 4, dqn_targets 6,
checkpoint 4, per 8, nstep 8).

### Deliverables
`reports/PHOENIX_RL_IMPLEMENTATION_REPORT.md`, this log, `README.md`,
`docs/PHOENIX_IMPLEMENTATION_PLAN.md`.

### Decision
Implementation complete (smoke-validated). Full training left to the user via
documented commands.

---

## Revision R1 — Review feedback on the report

**Status: Completed**

Addressed 8 reviewer points before treating the docs as a result report:

1. **Number/artifact sync.** Removed scratch `outputs/smoke`; regenerated the
   canonical set cleanly (all 6 at 3000 env steps into `outputs/phoenix`, seed 42).
   Report tables now generated from `src.compare` + new `src.eval_table`, with
   provenance (exact commands, artifact paths, per-run runtimes, device). Verified
   report §7.2 == `evaluation_table.csv`.
2. **Budget units.** Renamed config keys `*_frames`→`*_steps`; documented that
   `total_timesteps` = environment steps (agent decisions after frame_skip=4),
   10M steps ≈ 40M ALE frames. Updated configs/train.py/conftest/docs/README.
3. **Smoke framing.** "validate correctness" → "confirm basic operation +
   regression check"; correctness of invariants attributed to unit tests only.
4. **Reliable eval protocol.** Added `bootstrap_ci` to `evaluation.py` and a new
   `src/eval_table.py` (greedy, fixed eval seed, N episodes, 95% bootstrap CI,
   median/min/max, n_train_seeds). Ran at 30 eps/run; documented 3–5 seeds /
   30–100 eps recommendation; random labelled sanity-check only.
5. **Reference baseline.** "standard Atari-DQN" → "reference baseline"; added full
   hyperparameter table with deviations from classic DQN (replay 100k, Adam 1e-4).
6. **Resume.** Corrected claim: checkpoints are eval/weight-reuse only; train
   resume (replay/RNG/n-step queue/global_step) is NOT implemented.
7. **References.** Added Mnih, van Hasselt, Wang, Schaul, Hessel, Machado (sticky
   actions), Sutton & Barto (n-step).
8. **Restructure.** VI report reorganised to research-question → method → protocol
   → results → limitations → conclusion → references; file-changes/bugs/task-log
   moved to appendices; "12 tasks" replaced by deliverables + acceptance criteria.

Fix: `eval_table` mislabeled the random run as `dqn` (read `cfg.algorithm.name`
from the reused base config) → now reads `algorithm` from `summary.json`.

Tests after all changes: **48 passed**; ruff `F,E9` clean.

Canonical report: `reports/BAO_CAO_TRIEN_KHAI_PHOENIX_VI.md`. EN report marked
superseded with key corrections applied inline.

---
