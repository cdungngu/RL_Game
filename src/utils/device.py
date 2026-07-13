"""Device selection. Never hard-code cuda; resolve ``auto`` at runtime."""
from __future__ import annotations

import torch


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device spec into a concrete :class:`torch.device`.

    ``auto`` picks CUDA when available, otherwise CPU. Any explicit spec
    (``cpu``, ``cuda``, ``cuda:0``) is honoured as-is so tests can force CPU.
    """
    if spec is None or spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def device_info(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        name = torch.cuda.get_device_name(idx)
        return f"{device} ({name})"
    return str(device)
