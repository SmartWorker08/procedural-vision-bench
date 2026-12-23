"""Study 01A: analytic oil-cap motion, independent of model evaluation."""

from math import cos, hypot, pi, sin
from statistics import fmean

CYCLE_MS = 6000
PERIOD_MS = 1000 / 60


def _position(ms: float) -> tuple[float, float]:
    phase = ms * 2 * pi / CYCLE_MS
    return 0.118 * sin(phase) + 0.016 * sin(3 * phase), 0.046 * cos(2 * phase)


def simulate(delay_ms: float) -> dict:
    if not 0 <= delay_ms <= 600:
        raise ValueError("delay must be between 0 and 600 ms")
    held, predicted = [], []
    for i in range(round(CYCLE_MS / PERIOD_MS)):
        t = i * PERIOD_MS
        x, y = _position(t)
        u, v = _position(t - delay_ms)
        a, b = _position(t - delay_ms - PERIOD_MS)
        px = u + (u - a) * (delay_ms / PERIOD_MS)
        py = v + (v - b) * (delay_ms / PERIOD_MS)
        held.append(100 * hypot(u - x, v - y))
        predicted.append(100 * hypot(px - x, py - y))
    return {
        "simulation": "01A — synthetic oil-cap trajectory",
        "delay_ms": delay_ms,
        "unit": "percent of image width",
        "mean_hold_error": fmean(held),
        "mean_prediction_error": fmean(predicted),
        "prediction_worse_samples": sum(p > h for p, h in zip(predicted, held, strict=True)),
        "samples": len(held),
    }
