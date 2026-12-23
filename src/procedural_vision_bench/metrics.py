"""Micro-averaged scores on validated, time-aligned decisions."""

from dataclasses import dataclass
from math import ceil
from statistics import fmean, median

from .adapters import Box, Prediction, Span
from .manifest import Sample


@dataclass(frozen=True)
class Decision:
    sample: Sample
    prediction: Prediction
    latency_ms: float


def temporal_iou(a: Span, b: Span) -> float:
    overlap = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return overlap / (max(a[1], b[1]) - min(a[0], b[0]))


def spatial_iou(a: Box, b: Box) -> float:
    def area(box: Box) -> float:
        return (box[2] - box[0]) * (box[3] - box[1])

    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (area(a) + area(b) - intersection)


def _mean(values: list) -> float | None:
    return fmean(values) if values else None


def summarize(decisions: list[Decision]) -> dict:
    correct, temporal, spatial = [], [], []
    unsupported, abstained, brier, recall = [], [], [], []
    latency = []
    for row in decisions:
        target = row.sample.target
        p = row.prediction
        hit = target is not None and p.step == target.step
        latency.append(row.latency_ms)
        abstained.append(p.step is None)
        if p.step is not None:
            brier.append((p.confidence - int(hit)) ** 2)
        if target is None:
            unsupported.append(p.step is not None)
        else:
            correct.append(hit)
            # Grounding an incorrect action must not earn localization credit.
            temporal.append(temporal_iou(target.span_ms, p.span_ms) if hit and p.span_ms else 0)
            spatial.append(spatial_iou(target.box, p.box) if hit and p.box else 0)
        if row.sample.recall_target is not None:
            recall.append(p.recalled_step == row.sample.recall_target)

    latency.sort()
    return {
        "counts": {
            "frames": len(latency),
            "answerable": len(correct),
            "insufficient": len(unsupported),
            "issued": len(brier),
            "probes": len(recall),
        },
        "step_accuracy": _mean(correct),
        "temporal_iou": _mean(temporal),
        "spatial_iou": _mean(spatial),
        "uncertainty": {
            "abstention_rate": _mean(abstained),
            "unsupported_cue_rate": _mean(unsupported),
            "issued_brier": _mean(brier),
        },
        "latency_ms": {
            "median": median(latency) if latency else None,
            "p95": latency[ceil(0.95 * len(latency)) - 1] if latency else None,
        },
        "memory_consistency": _mean(recall),
    }
