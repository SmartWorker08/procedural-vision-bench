import json
from dataclasses import replace
from importlib.resources import files
from shutil import copytree

import pytest
from jsonschema import Draft202012Validator

from procedural_vision_bench import Prediction, load_replay
from procedural_vision_bench.manifest import check_prediction


def test_packaged_schema():
    schema = files("procedural_vision_bench").joinpath("task.schema.json")
    Draft202012Validator.check_schema(json.loads(schema.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("id", "f0", "unique"),
        ("at_ms", 500, "increasing"),
        ("recall", "f3", "earlier"),
        ("recall", "f1", "earlier"),
        ("extra", True, "Additional properties"),
        ("png", "../outside.png", "inside"),
        ("target", {}, "not valid"),
    ],
)
def test_bad_frame(manifest, tmp_path, key, value, message):
    copytree(manifest.parent, tmp_path, dirs_exist_ok=True)
    obj = json.loads(manifest.read_text())
    obj["tasks"][0]["frames"][1][key] = value
    path = tmp_path / manifest.name
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match=message):
        load_replay(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("span_ms", [0, 501]),
        ("span_ms", [42, 42]),
        ("box", [0.4, 0.1, 0.3, 0.2]),
        ("box", [0, 0, 1.1, 1]),
        ("step", "unknown"),
    ],
)
def test_bad_reference(manifest, tmp_path, key, value):
    obj = json.loads(manifest.read_text())
    obj["tasks"][0]["frames"][0]["target"][key] = value
    path = tmp_path / manifest.name
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        load_replay(path)


@pytest.mark.parametrize(
    "change",
    [
        {"confidence": float("nan")},
        {"confidence": True},
        {"step": None},
        {"confidence": 1.01},
        {"step": "not-in-vocabulary"},
        {"span_ms": (0, 600)},
        {"box": (0.5, 0.2, 0.5, 0.7)},
        {"recalled_step": "turn_cue"},
    ],
)
def test_bad_prediction(replay, change):
    obs = replay.tasks[0][0].observation
    with pytest.raises(ValueError):
        check_prediction(replace(Prediction(obs.steps[0], 0.7), **change), obs)


def test_fingerprint_covers_image_bytes(manifest, replay, tmp_path):
    copytree(manifest.parent, tmp_path, dirs_exist_ok=True)
    path = tmp_path / manifest.name
    assert load_replay(path).fingerprint == replay.fingerprint
    frames = tmp_path / "frames"
    (frames / "car-0.png").write_bytes((frames / "car-1.png").read_bytes())
    assert load_replay(path).fingerprint != replay.fingerprint
