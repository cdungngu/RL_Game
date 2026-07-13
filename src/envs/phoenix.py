"""Single source of truth for building the Atari Phoenix environment.

Every algorithm (random, DQN, and all DQN variants) builds its environment
through :func:`make_env` so preprocessing is *identical* across experiments —
this is what makes the later comparison fair.

Design notes / correctness guarantees
-------------------------------------
* **No double frame-skipping.** ``ALE/Phoenix-v5`` ships with ``frameskip=4``.
  If we also let :class:`AtariPreprocessing` skip 4, the effective skip becomes
  16. We therefore build the base env with ``frameskip=1`` and let
  ``AtariPreprocessing`` own the single skip of 4. A runtime assertion verifies
  the base env skip is 1.
* **Action count is never hard-coded.** Callers read ``env.action_space.n``.
* **Observation is (frame_stack, screen_size, screen_size) uint8** — channels
  first, ready for the CNN, no extra transpose needed.
* **Episode statistics use RAW game score.** ``RecordEpisodeStatistics`` wraps
  *inside* the optional reward-clipping ``TransformReward`` so logged returns are
  the true Phoenix score while the agent may still train on clipped rewards.
* **Evaluation never clips rewards** and is a separate env instance, so it can
  never write into / disturb the training env.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import gymnasium as gym
from gymnasium.wrappers import (
    AtariPreprocessing,
    FrameStackObservation,
    RecordEpisodeStatistics,
    RecordVideo,
    TransformReward,
)

# ALE envs must be registered with gymnasium (1.0+). Importing ale_py registers
# them; register_envs makes the dependency explicit and lint-safe.
import ale_py

gym.register_envs(ale_py)


@dataclass
class EnvSpec:
    """Static description of the environment, read *from* the env, not hard-coded."""

    obs_shape: tuple
    n_actions: int
    env_id: str


def make_env(
    env_id: str = "ALE/Phoenix-v5",
    seed: int = 42,
    frame_stack: int = 4,
    screen_size: int = 84,
    grayscale: bool = True,
    sticky_action_probability: float = 0.25,
    full_action_space: bool = False,
    reward_clip: bool = True,
    terminal_on_life_loss: bool = False,
    noop_max: int = 30,
    eval_mode: bool = False,
    record_video: bool = False,
    video_dir: Optional[str] = None,
    video_episode_trigger: Optional[Callable[[int], bool]] = None,
    **_ignored,
) -> gym.Env:
    """Build a fully-wrapped Phoenix environment.

    Parameters mirror the ``env`` block of the YAML config. ``eval_mode`` forces
    reward clipping off (we always want raw scores at evaluation) regardless of
    ``reward_clip``.
    """
    render_mode = "rgb_array" if record_video else None

    # Base ALE env with frame-skipping DISABLED (skip owned by AtariPreprocessing).
    env = gym.make(
        env_id,
        frameskip=1,
        repeat_action_probability=sticky_action_probability,
        full_action_space=full_action_space,
        render_mode=render_mode,
    )

    # Guard: the innermost ALE env must not itself skip frames.
    base_skip = getattr(env.unwrapped, "_frameskip", None)
    if base_skip not in (1, None):
        raise RuntimeError(
            f"Double frame-skip detected: base env _frameskip={base_skip}, expected 1. "
            "AtariPreprocessing must own the single frame-skip."
        )

    # Optional raw-frame video (wraps base so it captures every rendered frame).
    if record_video:
        if video_dir is None:
            raise ValueError("record_video=True requires video_dir")
        trigger = video_episode_trigger or (lambda ep: True)
        env = RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=trigger,
            disable_logger=True,
        )

    # The single, canonical Atari preprocessing (grayscale + resize + skip 4).
    env = AtariPreprocessing(
        env,
        noop_max=noop_max,
        frame_skip=4,
        screen_size=screen_size,
        terminal_on_life_loss=terminal_on_life_loss,
        grayscale_obs=grayscale,
        grayscale_newaxis=False,
        scale_obs=False,  # keep uint8; the network scales to [0,1] on device
    )

    # Stack the last ``frame_stack`` frames -> (frame_stack, H, W).
    env = FrameStackObservation(env, stack_size=frame_stack)

    # Episode statistics recorded on RAW rewards (see module docstring).
    env = RecordEpisodeStatistics(env)

    # Reward clipping (training only) is the outermost wrapper.
    if reward_clip and not eval_mode:
        env = TransformReward(env, lambda r: float(np.sign(r)))

    # Seed the action space so env.action_space.sample() is reproducible.
    env.action_space.seed(seed)
    return env


def env_spec_from_config(cfg) -> EnvSpec:
    """Probe a throwaway env to read obs shape and action count from the env."""
    env_cfg = cfg.env
    env = make_env(
        env_id=env_cfg.id,
        seed=int(cfg.get("training", {}).get("seed", env_cfg.get("seed", 42))),
        frame_stack=env_cfg.frame_stack,
        screen_size=env_cfg.screen_size,
        grayscale=env_cfg.grayscale,
        sticky_action_probability=env_cfg.sticky_action_probability,
        full_action_space=env_cfg.full_action_space,
        reward_clip=False,
        terminal_on_life_loss=env_cfg.terminal_on_life_loss,
        noop_max=env_cfg.get("noop_max", 30),
    )
    try:
        spec = EnvSpec(
            obs_shape=tuple(env.observation_space.shape),
            n_actions=int(env.action_space.n),
            env_id=env_cfg.id,
        )
    finally:
        env.close()
    return spec


def make_env_from_config(cfg, eval_mode: bool = False, record_video: bool = False,
                         video_dir: Optional[str] = None,
                         video_episode_trigger: Optional[Callable[[int], bool]] = None) -> gym.Env:
    """Convenience wrapper that unpacks a Config into :func:`make_env`."""
    env_cfg = cfg.env
    seed = int(cfg.get("training", {}).get("seed", env_cfg.get("seed", 42)))
    return make_env(
        env_id=env_cfg.id,
        seed=seed,
        frame_stack=env_cfg.frame_stack,
        screen_size=env_cfg.screen_size,
        grayscale=env_cfg.grayscale,
        sticky_action_probability=env_cfg.sticky_action_probability,
        full_action_space=env_cfg.full_action_space,
        reward_clip=env_cfg.reward_clip,
        terminal_on_life_loss=env_cfg.terminal_on_life_loss,
        noop_max=env_cfg.get("noop_max", 30),
        eval_mode=eval_mode,
        record_video=record_video,
        video_dir=video_dir,
        video_episode_trigger=video_episode_trigger,
    )
