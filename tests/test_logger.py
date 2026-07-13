"""Regression tests for preserving scalar history across a resumed run."""

from src.utils.logger import MetricLogger


def test_resume_logger_keeps_existing_rows(tmp_path):
    logger = MetricLogger(str(tmp_path), use_tensorboard=False)
    logger.log_scalars(10, {"train/loss": 1.0})
    logger.close()

    resumed = MetricLogger(str(tmp_path), use_tensorboard=False, resume=True)
    resumed.log_scalars(20, {"train/loss": 0.5, "train/fps": 100.0})
    resumed.close()

    lines = (tmp_path / "metrics.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[1].startswith("10,")
    assert lines[2].startswith("20,")
