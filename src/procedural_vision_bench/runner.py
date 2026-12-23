"""Paired replay, including per-frame audit records."""

from dataclasses import asdict
from time import perf_counter_ns

from .adapters import Adapter
from .manifest import Replay, check_prediction
from .metrics import Decision, summarize


def _run(replay: Replay, adapter: Adapter) -> dict:
    decisions = []
    records = []
    for task in replay.tasks:
        adapter.reset()
        for sample in task:
            obs = sample.observation
            start = perf_counter_ns()
            prediction = adapter.predict(obs)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            try:
                check_prediction(prediction, obs)
            except ValueError as exc:
                raise ValueError(
                    f"{adapter.name} {sample.task_id}/{obs.frame_id}: {exc}"
                ) from exc
            decisions.append(Decision(sample, prediction, elapsed))
            records.append(
                {
                    "task_id": sample.task_id,
                    "frame_id": obs.frame_id,
                    "at_ms": obs.at_ms,
                    "prediction": asdict(prediction),
                    "latency_ms": elapsed,
                }
            )
    return {"adapter": adapter.name, "metrics": summarize(decisions), "records": records}


def compare(replay: Replay, *, cloud: Adapter, device: Adapter) -> dict:
    """Run separate adapters sequentially on exactly the same observations."""
    if cloud.deployment != "cloud" or device.deployment != "on-device":
        raise ValueError("expected cloud and on-device adapters, respectively")
    return {
        "protocol_version": 1,
        "synthetic": replay.synthetic,
        "replay_sha256": replay.fingerprint,
        "runs": {"cloud": _run(replay, cloud), "on-device": _run(replay, device)},
    }
