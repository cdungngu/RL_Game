"""Metric logging to TensorBoard and CSV.

The logger is deliberately schema-flexible: each ``log_scalars`` call may carry a
different subset of metrics (training-step metrics, per-episode metrics, eval
metrics). Rows are accumulated in memory and the CSV is (re)written on ``flush``
with the union of all seen columns. For the run sizes here this is cheap and
avoids losing data on interruption.
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, List

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard optional at import time
    SummaryWriter = None  # type: ignore


class MetricLogger:
    def __init__(
        self,
        output_dir: str,
        run_name: str = "run",
        use_tensorboard: bool = True,
        csv_name: str = "metrics.csv",
        resume: bool = False,
    ) -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, csv_name)
        self._rows: List[Dict[str, Any]] = []
        self._columns: List[str] = ["step"]

        # Retain observations already written before an interrupted run.  A
        # resumed trainer can therefore append progress rather than silently
        # replacing the earlier part of metrics.csv on its first checkpoint.
        if resume and os.path.isfile(self.csv_path):
            with open(self.csv_path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames:
                    self._columns = list(reader.fieldnames)
                    self._rows = list(reader)

        self.writer = None
        if use_tensorboard and SummaryWriter is not None:
            tb_dir = os.path.join(output_dir, "tb", run_name)
            self.writer = SummaryWriter(tb_dir)

    def log_scalars(self, step: int, metrics: Dict[str, Any]) -> None:
        row: Dict[str, Any] = {"step": step}
        for key, value in metrics.items():
            if value is None:
                continue
            row[key] = value
            if key not in self._columns:
                self._columns.append(key)
            if self.writer is not None:
                self.writer.add_scalar(key, float(value), step)
        self._rows.append(row)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()
        # Rewrite the full CSV with the union of columns seen so far.
        with open(self.csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._columns)
            writer.writeheader()
            for row in self._rows:
                writer.writerow(row)

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()
