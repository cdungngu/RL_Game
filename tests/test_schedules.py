"""Task 3 epsilon / beta linear schedule tests."""
from src.utils.schedules import linear_schedule


def test_endpoints():
    assert linear_schedule(0, 1.0, 0.01, 1_000_000) == 1.0
    assert linear_schedule(1_000_000, 1.0, 0.01, 1_000_000) == 0.01


def test_midpoint():
    mid = linear_schedule(500_000, 1.0, 0.0, 1_000_000)
    assert abs(mid - 0.5) < 1e-9


def test_clamps_after_duration():
    assert linear_schedule(5_000_000, 1.0, 0.01, 1_000_000) == 0.01


def test_beta_increasing():
    b0 = linear_schedule(0, 0.4, 1.0, 1_000_000)
    b1 = linear_schedule(500_000, 0.4, 1.0, 1_000_000)
    b2 = linear_schedule(1_000_000, 0.4, 1.0, 1_000_000)
    assert b0 < b1 < b2
    assert b0 == 0.4 and b2 == 1.0
