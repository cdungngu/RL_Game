"""Linear schedules for epsilon-greedy exploration and PER beta annealing."""
from __future__ import annotations


def linear_schedule(step: int, start: float, end: float, duration: float) -> float:
    """Linearly interpolate from ``start`` to ``end`` over ``duration`` steps,
    then hold at ``end``. ``duration <= 0`` returns ``end`` immediately."""
    if duration <= 0 or step >= duration:
        return end
    if step <= 0:
        return start
    fraction = step / duration
    return start + fraction * (end - start)
