import pytest

from procedural_vision_bench import Prediction
from procedural_vision_bench.metrics import Decision, spatial_iou, summarize, temporal_iou


def test_temporal_iou():
    assert temporal_iou((0, 100), (25, 50)) == 0.25
    assert temporal_iou((0, 20), (10, 30)) == pytest.approx(1 / 3)
    assert temporal_iou((0, 10), (10, 30)) == 0
    assert temporal_iou((20, 40), (0, 10)) == 0


def test_spatial_iou():
    a = (0, 0, 0.5, 1)
    assert spatial_iou(a, a) == 1
    assert spatial_iou(a, (0.25, 0, 0.75, 1)) == pytest.approx(1 / 3)
    assert spatial_iou(a, (0.5, 0, 1, 1)) == 0
    assert spatial_iou(a, (0, 0, 0.25, 0.5)) == 0.25


def test_denominators_and_gating(replay):
    first, second, unknown, last = replay.tasks[0]
    t = first.target
    wrong = Prediction(t.step, 1, second.target.span_ms, second.target.box, t.step)
    rows = [
        Decision(first, Prediction(t.step, 0.5, t.span_ms, t.box), 1),
        Decision(second, wrong, 2),
        Decision(unknown, Prediction(t.step, 0.5), 10),
        Decision(last, Prediction(), 3),
    ]
    scores = summarize(rows)
    for key in ("step_accuracy", "spatial_iou", "temporal_iou"):
        assert scores[key] == pytest.approx(1 / 3)
    assert scores["memory_consistency"] == 0.5
    assert scores["uncertainty"] == {
        "abstention_rate": 0.25,
        "unsupported_cue_rate": 1,
        "issued_brier": 0.5,
    }
    assert scores["latency_ms"] == {"median": 2.5, "p95": 10}


def test_missing_geometry_and_no_probes(replay):
    item = replay.tasks[0][0]
    rows = [Decision(item, Prediction(item.target.step, 1), ms) for ms in range(20, 0, -1)]
    scores = summarize(rows)
    assert scores["step_accuracy"] == 1
    assert scores["temporal_iou"] == scores["spatial_iou"] == 0
    assert scores["memory_consistency"] is None
    assert scores["uncertainty"]["unsupported_cue_rate"] is None
    assert scores["latency_ms"]["p95"] == 19


def test_all_abstain_on_insufficient_evidence(replay):
    scores = summarize([Decision(replay.tasks[0][2], Prediction(), 1)])
    assert scores["step_accuracy"] is None
    assert scores["uncertainty"] == {
        "abstention_rate": 1,
        "unsupported_cue_rate": 0,
        "issued_brier": None,
    }
