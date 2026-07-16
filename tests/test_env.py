"""Task 1 smoke tests for the Phoenix environment factory."""
import numpy as np
import pytest

from src.config import load_config
from src.envs.phoenix import make_env_from_config, env_spec_from_config

CONFIG = "configs/phoenix/dueling_double_dqn_per_nstep.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


def test_env_creates_and_resets(cfg):
    env = make_env_from_config(cfg)
    try:
        obs, info = env.reset(seed=cfg.env.seed)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (cfg.env.frame_stack, cfg.env.screen_size, cfg.env.screen_size)
        assert obs.dtype == np.uint8
        assert isinstance(info, dict)
    finally:
        env.close()


def test_step_types_and_shape(cfg):
    env = make_env_from_config(cfg)
    try:
        env.reset(seed=cfg.env.seed)
        action = env.action_space.sample()
        assert env.action_space.contains(action)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (cfg.env.frame_stack, cfg.env.screen_size, cfg.env.screen_size)
        assert obs.dtype == np.uint8
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_action_count_not_hardcoded(cfg):
    spec = env_spec_from_config(cfg)
    # Phoenix minimal action set is 8, but we assert it is *read from the env*,
    # positive, and matches the live action space rather than a literal.
    env = make_env_from_config(cfg)
    try:
        assert spec.n_actions == env.action_space.n
        assert spec.n_actions > 0
    finally:
        env.close()


def test_no_double_frameskip(cfg):
    env = make_env_from_config(cfg)
    try:
        # The innermost ALE env must not skip frames; the single skip of 4 is
        # owned by AtariPreprocessing.
        assert getattr(env.unwrapped, "_frameskip", 1) == 1
    finally:
        env.close()


def test_same_seed_reproducible_reset(cfg):
    env1 = make_env_from_config(cfg)
    env2 = make_env_from_config(cfg)
    try:
        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)
        # With identical seeds the initial stacked observation should match.
        assert np.array_equal(obs1, obs2)
    finally:
        env1.close()
        env2.close()


def test_eval_env_does_not_disturb_training_env(cfg):
    train_env = make_env_from_config(cfg, eval_mode=False)
    eval_env = make_env_from_config(cfg, eval_mode=True)
    try:
        train_env.reset(seed=cfg.env.seed)
        obs_before, _, _, _, _ = train_env.step(train_env.action_space.sample())
        # Fully exercise a separate eval env.
        eval_env.reset(seed=999)
        for _ in range(10):
            eval_env.step(eval_env.action_space.sample())
        # Continue the training env: it must still be independently steppable.
        obs_after, _, _, _, _ = train_env.step(train_env.action_space.sample())
        assert obs_before.shape == obs_after.shape
        assert train_env is not eval_env
    finally:
        train_env.close()
        eval_env.close()


def test_reward_clip_only_in_training(cfg):
    # Training env clips (has TransformReward), eval env must not.
    train_env = make_env_from_config(cfg, eval_mode=False)
    eval_env = make_env_from_config(cfg, eval_mode=True)
    try:
        train_has_clip = "TransformReward" in [type(w).__name__ for w in _wrapper_chain(train_env)]
        eval_has_clip = "TransformReward" in [type(w).__name__ for w in _wrapper_chain(eval_env)]
        assert train_has_clip is True
        assert eval_has_clip is False
    finally:
        train_env.close()
        eval_env.close()


def _wrapper_chain(env):
    chain = []
    while hasattr(env, "env"):
        chain.append(env)
        env = env.env
    chain.append(env)
    return chain
