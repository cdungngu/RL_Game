"""Checkpoint save/load. The agent assembles the state dict; these helpers just
handle the torch (de)serialisation and directory creation."""
from __future__ import annotations

import os
from typing import Any, Dict

import torch


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location=None) -> Dict[str, Any]:
    # weights_only=False: our checkpoints intentionally include config metadata.
    return torch.load(path, map_location=map_location, weights_only=False)
