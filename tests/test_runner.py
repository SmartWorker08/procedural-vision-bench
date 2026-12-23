import json

import pytest

from procedural_vision_bench import MockAdapter, Prediction, compare
from procedural_vision_bench.cli import main
from procedural_vision_bench.marker import simulate


class Recorder:
    name = "always-wait"

    def __init__(self, deployment):
        self.deployment = deployment
        self.tasks = []

    def reset(self):
        self.tasks.append([])

    def predict(self, observation):
        assert not hasattr(observation, "target")
        assert not hasattr(observation, "recall_target")
        self.tasks[-1].append(observation)
        return Prediction()


def test_pairing_and_clock(replay, monkeypatch):
    stamps = iter(range(0, 100_000_000, 2_000_000))
    monkeypatch.setattr("procedural_vision_bench.runner.perf_counter_ns", lambda: next(stamps))
    a, b = Recorder("cloud"), Recorder("on-device")
    report = compare(replay, cloud=a, device=b)
    assert a.tasks == b.tasks == [[item.observation for item in task] for task in replay.tasks]
    assert report["synthetic"]
    for run in report["runs"].values():
        assert run["metrics"]["latency_ms"] == {"median": 2, "p95": 2}
        assert run["metrics"]["step_accuracy"] == 0


def test_reversed_deployments_rejected(replay):
    with pytest.raises(ValueError, match="expected cloud"):
        compare(replay, cloud=Recorder("on-device"), device=Recorder("cloud"))


def test_mock_recall_uses_own_prediction(replay):
    adapter = MockAdapter("on-device")
    answers = [adapter.predict(s.observation) for s in replay.tasks[0]]
    assert answers[1].step == answers[0].step == "filler_cap"
    assert answers[2].step is None
    assert answers[3].recalled_step == "filler_cap"
    assert replay.tasks[0][3].recall_target == "turn_cue"
    adapter.reset()
    assert adapter.predict(replay.tasks[0][3].observation).recalled_step is None


def test_cli(manifest, tmp_path):
    path = tmp_path / "report.json"
    args = ["eval", str(manifest), "--output", str(path)]
    assert main(args) == 0
    report = json.loads(path.read_text())
    assert "mock" in report["mode"]
    for run in report["runs"].values():
        scores = run["metrics"]
        assert scores["step_accuracy"] == pytest.approx(5 / 6)
        assert scores["memory_consistency"] == pytest.approx(3 / 4)
        assert scores["uncertainty"]["unsupported_cue_rate"] == 0
        assert len(run["records"]) == scores["counts"]["frames"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_oil_cap_reference_simulation():
    zero = simulate(0)
    assert zero["mean_hold_error"] == zero["mean_prediction_error"] == 0
    reference = simulate(240)
    assert reference["mean_hold_error"] == pytest.approx(2.51, abs=0.005)
    assert reference["mean_prediction_error"] == pytest.approx(0.61, abs=0.005)
    assert reference["prediction_worse_samples"] == 30
    with pytest.raises(ValueError):
        simulate(-1)
