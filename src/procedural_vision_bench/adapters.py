"""Adapter boundary: no paths, reference labels or future frames."""

from dataclasses import dataclass
from io import BytesIO
from typing import Literal, Protocol

from PIL import Image

Box = tuple[float, float, float, float]
Span = tuple[int, int]


@dataclass(frozen=True)
class Observation:
    prompt: str
    steps: tuple[str, ...]
    frame_id: str
    at_ms: int
    png: bytes
    recall: str | None = None


@dataclass(frozen=True)
class Prediction:
    """No step means abstention. Recall is a separate, optional answer."""

    step: str | None = None
    confidence: float | None = None
    span_ms: Span | None = None
    box: Box | None = None
    recalled_step: str | None = None


class Adapter(Protocol):
    name: str
    deployment: Literal["cloud", "on-device"]

    def reset(self) -> None:
        """Clear all task-local state before each replay."""

    def predict(self, observation: Observation) -> Prediction:
        """Return one completed decision synchronously, including any network wait."""


class MockAdapter:
    """Synthetic color-key demo. Both deployment labels run this same local code."""

    name = "mock-color-key"

    def __init__(self, deployment: Literal["cloud", "on-device"]):
        self.deployment = deployment
        self.reset()

    def reset(self) -> None:
        self.history: dict[str, str] = {}
        self.last_ms = 0

    def predict(self, observation: Observation) -> Prediction:
        with Image.open(BytesIO(observation.png)) as image:
            # The synthetic fixture uses saturated amber for an active region.
            mask = image.convert("RGB").getchannel("R").point(lambda r: 255 if r > 240 else 0)
            bounds = mask.getbbox()
            w, h = image.size

        recall = self.history.get(observation.recall) if observation.recall else None
        start = self.last_ms
        self.last_ms = observation.at_ms
        if not bounds or start >= observation.at_ms:
            return Prediction(recalled_step=recall)

        left, top, right, bottom = bounds
        # Toy assumption: the vocabulary is in left-to-right screen order.
        index = (left + right) * len(observation.steps) // (2 * w)
        step = observation.steps[index]
        self.history[observation.frame_id] = step
        return Prediction(
            step,
            0.8,
            (start, observation.at_ms),
            (left / w, top / h, right / w, bottom / h),
            recall,
        )
