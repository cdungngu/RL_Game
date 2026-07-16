"""Load the final pipeline configuration and optional CLI overrides."""
from __future__ import annotations

import os
from typing import Any, Dict, List

import yaml


class AttrDict(dict):
    """A dict whose keys are also accessible as attributes (recursively).

    Used so config can be read as ``cfg.algorithm.gamma`` while remaining a
    plain, serialisable mapping.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, AttrDict):
            return value
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = self._wrap(value)

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain (nested) ``dict`` copy, safe for YAML/JSON dumping."""
        out: Dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, AttrDict):
                out[key] = value.to_dict()
            elif isinstance(value, list):
                out[key] = [v.to_dict() if isinstance(v, AttrDict) else v for v in value]
            else:
                out[key] = value
        return out


# Config is just an AttrDict at the top level, with helpers attached below.
Config = AttrDict


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path!r} must contain a mapping at top level.")
    return data


def load_config(path: str, overrides: List[str] | None = None) -> Config:
    """Load a YAML config and apply CLI overrides.

    Parameters
    ----------
    path:
        Path to the leaf config file.
    overrides:
        Optional list of ``dotted.key=value`` strings (from the CLI). Values are
        parsed as YAML scalars so ``training.total_timesteps=20000`` works.
    """
    path = os.path.abspath(path)
    cfg = Config(_load_yaml(path))
    if overrides:
        for item in overrides:
            _apply_override(cfg, item)
    return cfg


def _apply_override(cfg: Config, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override {item!r} must be of the form key.subkey=value")
    key, value = item.split("=", 1)
    parsed = yaml.safe_load(value)
    node: Any = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = AttrDict._wrap(parsed)


def resolve_seed(cfg: Config) -> int:
    """The master seed used everywhere is ``training.seed`` (env.seed is fallback)."""
    training = cfg.get("training", {})
    if "seed" in training:
        return int(training["seed"])
    return int(cfg.get("env", {}).get("seed", 0))
