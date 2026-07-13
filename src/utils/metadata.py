"""Runtime metadata capture for reproducibility (written to runtime_metadata.json)."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def _safe_version(module_name: str) -> Optional[str]:
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", None)
    except Exception:
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def collect_metadata(seed: int, device: str) -> Dict[str, Any]:
    """Gather versions, OS, device, git commit and a start timestamp."""
    return {
        "python_version": sys.version.split()[0],
        "torch_version": _safe_version("torch"),
        "gymnasium_version": _safe_version("gymnasium"),
        "ale_py_version": _safe_version("ale_py"),
        "numpy_version": _safe_version("numpy"),
        "os": platform.platform(),
        "device": device,
        "git_commit": _git_commit(),
        "seed": seed,
        "start_time": datetime.now(timezone.utc).isoformat(),
        "end_time": None,
        "total_runtime_seconds": None,
    }


def finalize_metadata(metadata: Dict[str, Any], start_perf: float, end_perf: float) -> Dict[str, Any]:
    metadata = dict(metadata)
    metadata["end_time"] = datetime.now(timezone.utc).isoformat()
    metadata["total_runtime_seconds"] = round(end_perf - start_perf, 3)
    return metadata


def save_metadata(metadata: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
