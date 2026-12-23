"""Load and freeze a complete replay before starting either timer."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from io import BytesIO
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image

from .adapters import Box, Observation, Prediction, Span


@dataclass(frozen=True)
class Target:
    step: str
    span_ms: Span
    box: Box


@dataclass(frozen=True)
class Sample:
    task_id: str
    observation: Observation
    target: Target | None
    recall_target: str | None


@dataclass(frozen=True)
class Replay:
    synthetic: bool
    fingerprint: str
    tasks: tuple[tuple[Sample, ...], ...]


def _geometry(span: Span | None, box: Box | None, at_ms: int) -> None:
    if span is not None and not (
        isinstance(span, tuple)
        and len(span) == 2
        and all(type(v) is int for v in span)
        and 0 <= span[0] < span[1] <= at_ms
    ):
        raise ValueError("span_ms must satisfy 0 <= start < end <= at_ms")
    if box is not None and not (
        isinstance(box, tuple)
        and len(box) == 4
        and all(type(v) in (float, int) for v in box)
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    ):
        raise ValueError("box must be a positive-area normalized xyxy tuple")


def check_prediction(p: Prediction, obs: Observation) -> None:
    if not isinstance(p, Prediction):
        raise ValueError("adapter must return a Prediction")
    if p.recalled_step is not None and (not obs.recall or p.recalled_step not in obs.steps):
        raise ValueError("unexpected recall or unknown recalled step")
    if p.step is None:
        if any(v is not None for v in (p.confidence, p.span_ms, p.box)):
            raise ValueError("abstention must omit confidence, span and box")
        return
    if p.step not in obs.steps:
        raise ValueError("step outside task vocabulary")
    if type(p.confidence) not in (int, float) or not 0 <= p.confidence <= 1:
        raise ValueError("an emitted step requires confidence in [0, 1]")
    _geometry(p.span_ms, p.box, obs.at_ms)


def _png(root: Path, relative: str) -> bytes:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("PNG must be inside the manifest directory")
    data = path.read_bytes()
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        if image.is_animated:
            raise ValueError("expected a single PNG frame")
        image.load()
    return data


def load_replay(path: str | Path) -> Replay:
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    schema = files(__package__).joinpath("task.schema.json").read_text(encoding="utf-8")
    error = next(Draft202012Validator(json.loads(schema)).iter_errors(manifest), None)
    if error:
        raise ValueError(f"{error.json_path}: {error.message}")

    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = sha256(canonical.encode())
    tasks = []
    task_ids = set()
    for task in manifest["tasks"]:
        tid = task["id"]
        if tid in task_ids:
            raise ValueError(f"duplicate task: {tid}")
        task_ids.add(tid)
        steps = tuple(task["steps"])
        answers: dict[str, str] = {}
        seen = set()
        last = -1
        samples = []
        for frame in task["frames"]:
            fid, at = frame["id"], frame["at_ms"]
            if fid in seen or type(at) is not int or at <= last:
                raise ValueError(f"{tid}/{fid}: need unique IDs and increasing integer times")
            last = at
            seen.add(fid)
            recall = frame.get("recall")
            if recall is not None and recall not in answers:
                raise ValueError(f"{tid}/{fid}: recall must refer to an earlier labeled frame")
            target = None
            if (raw := frame["target"]) is not None:
                target = Target(raw["step"], tuple(raw["span_ms"]), tuple(raw["box"]))
                if target.step not in steps:
                    raise ValueError(f"{tid}/{fid}: step outside task vocabulary")
                _geometry(target.span_ms, target.box, at)
                answers[fid] = target.step

            data = _png(path.parent, frame["png"])
            digest.update(sha256(data).digest())
            obs = Observation(task["prompt"], steps, fid, at, data, recall)
            samples.append(Sample(tid, obs, target, answers.get(recall)))
        tasks.append(tuple(samples))
    return Replay(manifest["synthetic"], digest.hexdigest(), tuple(tasks))
