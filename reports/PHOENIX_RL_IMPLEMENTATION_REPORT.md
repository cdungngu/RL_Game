# Phoenix RL Implementation Report

**Environment:** `ALE/Phoenix-v5` · **Family:** DQN → Double → Dueling Double → +PER → +N-step
**Host:** Windows 11, RTX 3070 Ti (8 GB, CUDA), Python 3.13.1, torch 2.6.0+cu124, gymnasium 1.3.0, ale-py 0.12.0

> **⚠️ Superseded.** The canonical, review-corrected report is the Vietnamese
> [BAO_CAO_TRIEN_KHAI_PHOENIX_VI.md](BAO_CAO_TRIEN_KHAI_PHOENIX_VI.md) (research-
> report structure, reliable eval protocol with bootstrap CI, hyperparameter table,
> references). This English file is kept for reference with the key corrections
> applied inline.
>
> **Status of results:** All numbers come from **short smoke runs (3 000
> *environment steps* = agent decisions after `frame_skip=4`, ≈ 12M ALE frames)**.
> They **confirm basic operation** (end-to-end run, no NaN, artifacts created) and
> serve as **regression checks**; they do **NOT** establish full algorithmic
> correctness (that is covered by unit tests) or performance. Full training
> (millions of env steps, multi-seed) is left to the user via §17.

---

## 1. Executive Summary

- **Goal.** A single, fair, reproducible pipeline that trains, evaluates and
  compares the DQN family on Atari Phoenix, in two phases (algorithmic
  improvements, then replay/target improvements).
- **Scope delivered.** Environment factory, configurable DQN agent, uniform +
  prioritized replay, N-step returns, random baseline, training/evaluation/
  comparison/ablation CLIs, 48 unit/smoke tests, docs, log and this report.
- **Algorithms implemented.** Random, Vanilla DQN, Double DQN, Dueling Double
  DQN, +PER, +PER+N-step — all switched by config, no duplicated trainers.
- **Completion.** All 12 tasks **Completed** (smoke-validated). See §12 & §15.
- **Test result.** `pytest -q` → **48 passed**. Static checks clean.
- **Smoke-training result.** Every variant trains end-to-end on GPU with finite
  loss, no NaN/Inf, target sync, checkpointing, evaluation and video working.

## 2. Initial Repository Assessment

The working directory was **completely empty** — no git repo, no source, no
dependency manifest, no tests. Consequently:

- **Reused:** nothing (greenfield).
- **Written new:** the entire pipeline (see §13).
- The host had Python 3.8 (system) and 3.13; **3.13 was chosen** for modern
  gymnasium/ale-py/torch support, isolated in a project `.venv`. torch was
  installed from the CUDA 12.4 wheel index; the rest from PyPI.

## 3. Final Architecture

```
Phoenix env (ALE/Phoenix-v5, frameskip=1)
  → AtariPreprocessing (grayscale, 84×84, frame_skip=4, noop_max=30)
  → FrameStackObservation (4)            → obs (4,84,84) uint8
  → RecordEpisodeStatistics (raw score)
  → [train only] TransformReward(sign)   (reward clipping)
        │
        ▼
  (N-step accumulator, optional)  → Replay buffer (uniform | prioritized/sum-tree)
        │                                        │ sample Batch(+IS weights,indices)
        ▼                                        ▼
  Q-network (NatureCNN → plain head | value+advantage streams)
        │  ε-greedy (linear schedule)           │ Double/1-step target (no_grad)
        ▼                                        ▼
  action → env                          Huber × IS-weight loss → Adam + grad-clip
                                                 │  update PER priorities
                                                 ▼
                              hard target sync → eval (greedy) → CSV/TensorBoard + checkpoints
```

```mermaid
flowchart LR
    E[ALE/Phoenix-v5\nframeskip=1] --> P[AtariPreprocessing\nframe_skip=4]
    P --> F[FrameStack 4] --> N[N-step acc?]
    N --> B[(Replay: uniform|PER)]
    B -->|Batch| Q[Q-net: plain|dueling]
    Q -->|ε-greedy| E
    Q --> T[Target: 1-step|double\nno_grad]
    T --> L[Huber × IS-weight]
    L --> O[Adam + grad clip]
    O -->|priorities| B
    O --> S[hard target sync]
    S --> V[Eval greedy → metrics/video]
```

**Design principle:** one agent, behaviour toggled by config
(`double_dqn`, `dueling`, `per.enabled`, `n_step.enabled`). This is what keeps
the six experiments a *fair* comparison and the codebase DRY.

## 4. Environment Implementation

| Aspect | Choice | Why |
| --- | --- | --- |
| Env ID | `ALE/Phoenix-v5` | required target; v5 = sticky actions + ALE namespace |
| Base frameskip | **1** | v5 defaults to 4; disabling it lets the wrapper own the single skip |
| Preprocessing skip | **4** (`AtariPreprocessing`) | standard Atari; max-pools last 2 frames |
| **Double-skip guard** | runtime assert `unwrapped._frameskip == 1` | prevents effective skip of 16 |
| Grayscale + resize | 84×84 grayscale | Nature-DQN convention |
| Frame stack | 4 → obs `(4,84,84)` uint8 | temporal info; channels-first for CNN |
| Sticky actions | p=0.25 (config) | v5 stochasticity |
| Action space | `Discrete(8)`, read via `env.action_space.n` | **never hard-coded** |
| Reward clipping | `sign`, **training only**; eval raw | stabilises DQN; eval reports true score |
| Episode stats | `RecordEpisodeStatistics` inside the clip wrapper | logs raw game score |
| terminated/truncated | only `terminated` kills the bootstrap | correct Bellman target |
| Eval env | separate instance, `eval_mode=True` | never disturbs the training env |

All of the above is centralised in `src/envs/phoenix.py` and driven by the `env`
block of the YAML config.

## 5. Random Agent

`src/agents/random_agent.py` + `src/random_baseline.py`. Samples
`env.action_space.sample()`, runs N episodes on the eval env (raw rewards),
records return/length, writes `metrics.json` + `episodes.csv` + optional video.
It validated the env, evaluation loop, metrics and video before any learning.

- Standalone run (3 eps): mean **393.3** (min 280 / max 460), video written.
- Ablation run (5 eps, seeded): mean **1050.0**, std **707.6** — huge variance,
  illustrating why a strong lower baseline and multi-seed evaluation matter.

## 6. Vanilla DQN

- **Network:** Nature CNN (32/64/64 conv → 512 → n_actions); flatten size
  **inferred** via a dummy forward (no magic 3136).
- **Replay:** uniform, uint8 storage, circular index, `terminated` bootstrap mask.
- **Target net:** hard sync every `target_update_frequency`; never in optimizer.
- **Exploration:** ε linear 1.0→0.01 over 1M env steps.
- **Loss / target:** `y = r + γ(1−terminated)·max_a Q_target(s',a)`, Huber, target
  under `no_grad`.
- **Hyperparameters (base.yaml):** γ0.99, lr1e-4, batch32, replay100k,
  learning_starts20k, train_freq4, target_update10k, grad-clip10.
- **Smoke:** 4 000 steps in 13.2 s (GPU), loss 0.004 finite, eval + checkpoints OK.
- **Limitation:** single-network max ⇒ Q-value overestimation (addressed next).

## 7. Double DQN

- **Difference:** decouples selection from evaluation:
  `a* = argmax_a Q_online(s',a)`, `y = r + γ(1−terminated)·Q_target(s',a*)`.
- **File/function:** `DQNAgent.compute_target`, branch on `algorithm.double_dqn`.
  **No new trainer.**
- **Unit test proof:** with `Q_online=[.1,.2,.9]` (argmax 2), `Q_target=[.5,.7,.3]`
  (argmax 1): vanilla target uses 0.7 (max); double uses 0.3 (target at online's
  argmax). Tests assert both values and that they differ.
- **Meaning:** curbs the systematic overestimation from using one `max` to both
  pick and score the next action.

## 8. Dueling Double DQN

- **Streams:** shared encoder → value `V(s)` `[B,1]` and advantage `A(s,a)` `[B,A]`.
- **Aggregation:** `Q = V + A − mean_a A` (mean over the **action** dim, per
  sample: `advantage.mean(dim=1, keepdim=True)`).
- **Tests:** output/value/advantage shapes; `mean_a(Q−V) ≈ 0`; gradients reach
  **both** streams (asymmetric loss, since summing Q over all actions cancels the
  centered advantage); save/load; double target still correct.
- **Why for Phoenix:** many frames are "dodge/aim" states where the state value
  matters more than the exact action — dueling estimates `V(s)` directly.

## 9. Prioritized Experience Replay

- **Data structure:** array **sum tree** (`sum_tree.py`), O(log N) sampling; leaves
  hold `priority**α`.
- **α (0.6):** priority exponent. **β (0.4→1.0):** IS correction, annealed.
- **Sampling:** stratified proportional — `P(i)=p_i^α/Σp^α`.
- **IS weight:** `w_i=(N·P(i))^{−β}`, normalised by the **batch max** (per spec).
- **Priority update:** agent passes `p_i=|δ_i|+ε`; buffer floors at ε (never 0),
  tracks running max for new transitions.
- **Loss change:** `L = mean(w_i · Huber_i)`.
- **Tests (8):** sum-tree correctness; high-priority sampled far more; valid
  indices; weights ∈ (0,1] and max=1; β spreads weights; update changes leaf and
  never zero; new=max priority; wrap-around consistency.
- **Memory/perf:** tree adds `2·capacity` float64; sampling stays O(batch·log N).

## 10. N-step Learning

- **Queue:** per-episode accumulator (`nstep.py`) emitting
  `(s_t,a_t,R^{(n)},s_{t+n},terminated_n,truncated_n,n_actual)` with
  `R^{(n)}=Σ_{k=0}^{n−1} γ^k r_{t+k}`.
- **Terminal handling:** sum stops early on a real terminal (sets mask,
  `n_actual<n`); `truncated` keeps the bootstrap mask **off**.
- **Flush:** on terminated/truncated the tail is drained so no transition is lost.
- **PER compatibility:** priorities use the TD error of the **n-step** target; the
  agent's discount is `γ**n_actual` per sample.
- **Tests (8):** hand value `1+0.9·2+0.9²·3=5.23`; `n=1` == one-step; terminal at
  n; episode shorter than n; truncation mask; flush empties; next-state = t+n;
  4-step discounts `1+.5+.25+.125`.

## 11. Experiment Design (fairness)

Every run shares, via the config system: env ID, preprocessing, frameskip,
sticky-action prob, action space, reward-clipping policy, training budget,
evaluation protocol (greedy, N eps, raw score), checkpoint rule (`final.pt`), and
seed set. Only the algorithm flags/buffer differ. Multi-seed (42, 123, 2026) is
supported by `--seeds`; smoke used seed 42.

## 12. Results (SMOKE — correctness only, 3 000 steps)

| Algorithm | Steps | Eval mean | Eval std | Best | Mean Q | TD loss | FPS | Runtime s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 0 | 1050.0 | 707.6 | 1970 | — | — | — | 4.2 |
| dqn | 3000 | 70.0 | 10.0 | 80 | 0.317 | 0.0188 | 471 | 12.1 |
| double_dqn | 3000 | 140.0 | 100.0 | 240 | 0.169 | 0.0140 | 440 | 12.5 |
| dueling_double_dqn | 3000 | 140.0 | 20.0 | 160 | 0.138 | 0.0136 | 427 | 14.6 |
| dueling_double_dqn_per | 3000 | 190.0 | 90.0 | 280 | 0.580 | 0.0107 | 414 | 14.4 |
| dueling_double_dqn_per_nstep3 | 3000 | 90.0 | 10.0 | 100 | 0.711 | 0.0267 | 390 | 19.5 |

Figures in `outputs/phoenix/comparison/` (train return, smoothed, TD loss, mean Q,
episode length, eval-return).

> **These results confirm basic operation (regression check) and are NOT
> sufficient for correctness or performance conclusions.** See the Vietnamese
> report §7.2 for the reliable eval table (30 episodes, fixed eval seed, bootstrap
> 95% CI). Note the random agent "beats" the agents here:
> after only ~2 500 gradient updates the ε-annealed DQNs have barely learned,
> while random play scores freely in Phoenix. This is the expected smoke-test
> picture and the reason full training + multiple seeds are required.

## 13. Changes by File

All files **Created** (empty repo ⇒ no backward-compat concerns).

| File | C/M | Purpose |
| --- | --- | --- |
| `requirements.txt`, `.gitignore`, `pytest.ini`, `README.md` | C | deps, ignores, test cfg, usage |
| `docs/PHOENIX_IMPLEMENTATION_PLAN.md` | C | plan |
| `configs/phoenix/base.yaml` + 5 variants | C | fair-comparison configs (extends/merge) |
| `src/config.py` | C | YAML load + `extends` deep-merge + CLI overrides |
| `src/envs/phoenix.py` | C | env factory; **double-frameskip guard**; wrappers |
| `src/utils/device.py` | C | `auto` device resolution |
| `src/utils/seeding.py` | C | seed python/numpy/torch |
| `src/utils/schedules.py` | C | linear ε / β schedule |
| `src/utils/logger.py` | C | TensorBoard + CSV logger |
| `src/utils/checkpoint.py` | C | torch save/load helpers |
| `src/utils/metadata.py` | C | runtime metadata (versions/os/device/git/time) |
| `src/networks/q_network.py` | C | NatureCNN, QNetwork, DuelingQNetwork, factory |
| `src/buffers/replay_buffer.py` | C | uniform buffer, uint8, bootstrap mask |
| `src/buffers/sum_tree.py` | C | O(log N) sum tree |
| `src/buffers/prioritized.py` | C | PER (proportional, IS weights) |
| `src/buffers/nstep.py` | C | N-step accumulator |
| `src/agents/random_agent.py` | C | random baseline |
| `src/agents/dqn_agent.py` | C | configurable agent (all variants) |
| `src/evaluation.py` | C | shared greedy eval / aggregation / savers |
| `src/train.py` | C | unified training loop + artifacts |
| `src/evaluate.py` | C | checkpoint eval + video + per-step CSV |
| `src/compare.py` | C | results table + learning-curve figures |
| `src/ablation.py` | C | 6-rung ladder × seeds |
| `src/random_baseline.py` | C | random baseline CLI |
| `tests/*.py` (8 files) | C | 48 unit/smoke tests |

## 14. Problems Encountered

1. **RecordVideo dependency** — *Problem:* `DependencyNotInstalled: MoviePy`.
   *Cause:* gymnasium video needs moviepy. *Fix:* `pip install moviepy` (added to
   reqs). *Validated:* random-agent + eval videos now render.
2. **Dueling advantage gradient test** — *Problem:* advantage stream grad = 0.
   *Cause (not a bug):* summing Q over all actions cancels the centered advantage
   (`Σ_a(A−mean A)=0`). *Fix:* asymmetric loss in the test. *Validated:* both
   streams receive gradient.
3. **Schedule endpoint rounding** — *Problem:* `linear_schedule(...)` returned
   `0.01000…009 ≠ 0.01`. *Cause:* float arithmetic. *Fix:* short-circuit exact
   endpoints. *Validated:* endpoint tests pass.
4. **N-step test index mistake** — *Problem:* two tests failed. *Cause:* used
   tuple index 5 (`truncated`) for `steps` (index 6). *Fix:* corrected test
   indices; the accumulator was already correct. *Validated:* 8/8 pass.
5. **numpy 2 `trapz` deprecation** — *Fix:* use `np.trapezoid` when available.
6. **Potential double frameskip** (designed-out, not hit) — base env forced to
   `frameskip=1` with a runtime assertion; test `test_no_double_frameskip` guards it.

## 15. Tests Performed

Command: `.venv\Scripts\python -m pytest -q` → **48 passed in ~4.5 s**.

| Suite | # | Covers |
| --- | ---: | --- |
| test_env | 7 | create/reset, step types, action-from-env, no double skip, seed repro, eval isolation, clip train-only |
| test_network | 7 | flatten inference, shapes, dueling aggregation & gradients, factory, CPU |
| test_replay_buffer | 4 | insert, wrap-around, sample shapes/dtype/device, bootstrap mask |
| test_schedules | 4 | ε/β endpoints, midpoint, clamp, monotonicity |
| test_dqn_targets | 6 | vanilla/double/terminal/n-step targets (hand values), no-grad |
| test_checkpoint | 4 | target sync (sync→diverge→resync), params change, save/load roundtrip, no-NaN |
| test_per | 8 | sum tree, priority bias, IS weights, β spread, non-zero priority, new=max, wrap |
| test_nstep | 8 | hand returns, n=1 equiv, terminal/short/truncation, flush, next-state, discounts |

Static: `compileall` OK, import check OK, `ruff check --select F,E9` clean.
Smoke training: dqn, double, dueling, +PER, +PER+N-step and the full ablation all
run to completion on GPU with finite metrics and no NaN/Inf.

## 16. Known Limitations

- **Smoke only** — 3 000 steps ≠ converged agents; numbers are correctness proofs.
- **Single seed** in the smoke ablation (multi-seed supported, not yet run).
- **No hyperparameter tuning**; base values are a *reasonable reference baseline*,
  not a tuned or exact reproduction of classic DQN (e.g. replay 100k vs 1M, Adam
  lr 1e-4 vs RMSProp). Full HP table + citations: Vietnamese report §4 & §10.
- **No statistical-significance testing** (needs multi-seed full runs).
- **Videos** are from smoke checkpoints (weak play) — flagged as such.
- **Replay memory** — uniform/PER store obs+next_obs as uint8 (≈5.6 GB per 100k
  for (4,84,84)). Large capacities need RAM headroom; scale `replay_capacity`.
- **Checkpoints are for evaluation / weight-reuse only.** Training **resume is not
  implemented**: `agent.load()` restores online/target/optimizer/learn_step, but the
  train loop does not restore the replay buffer, RNG state, N-step queue or
  `global_step`. True resume is future work.

## 17. Full Training Guide

Full single run (per algorithm), 10M env steps (config default; ≈ 40M ALE frames):

```bash
python -m src.train --config configs/phoenix/dqn.yaml
python -m src.train --config configs/phoenix/double_dqn.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn_per.yaml
python -m src.train --config configs/phoenix/dueling_double_dqn_per_nstep.yaml
```

Multi-seed ablation (the whole ladder):

```bash
python -m src.ablation --seeds 42 123 2026 --output-dir outputs/phoenix
```

Evaluate + record video + per-step CSV:

```bash
python -m src.evaluate \
  --checkpoint outputs/phoenix/phoenix_dueling_double_dqn_per_seed42/checkpoints/final.pt \
  --episodes 10 --record-video --per-step-csv
```

Plots + reliable eval table + override example (note: no train resume yet):

```bash
python -m src.compare    --runs outputs/phoenix
python -m src.eval_table --runs outputs/phoenix --episodes 30 --eval-seed 100000
python -m src.train --config configs/phoenix/dqn.yaml --set training.seed=123
```

Tips for the 8 GB / RTX 3070 Ti host: keep `replay_capacity` ≤ ~200k unless you
have >16 GB RAM; the model itself is tiny and fits easily. TensorBoard:
`tensorboard --logdir outputs/phoenix`.

## 18. Recommended Next Steps

**Required before a final performance report**
- Run the full ablation at 5–10M env steps × seeds {42,123,2026}.
- Regenerate `compare` figures (eval-return bands) and fresh demo videos.

**Optional improvements**
- Memory-efficient frame-storage replay (store single frames, reconstruct stacks).
- Soft (Polyak) target updates; Adam ε / lr sweep; `n∈{3,5}` sweep.
- Serialize replay for true resume.

**Advanced research directions**
- Full Rainbow (add C51/QR-DQN distributional + NoisyNets).
- Recurrent (R2D2-style) or object-centric encoders for Phoenix.
- DQN vs PPO comparison under matched budgets.
