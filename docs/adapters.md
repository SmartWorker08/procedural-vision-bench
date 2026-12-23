# Connecting a model

[Protocol](protocol.md) · [Interface source](../src/procedural_vision_bench/adapters.py)

The CLI is deliberately offline. The Python API accepts any object matching `Adapter`. Here is a runnable negative control: a device that always waits, paired with the local mock.

```python
from typing import Literal

from procedural_vision_bench import (
    MockAdapter,
    Observation,
    Prediction,
    compare,
    load_replay,
)


class WaitOnly:
    name = "always-wait"
    deployment: Literal["cloud", "on-device"] = "on-device"

    def reset(self) -> None:
        # Stateless: there is no history to clear.
        pass

    def predict(self, observation: Observation) -> Prediction:
        return Prediction()


replay = load_replay("examples/synthetic/tasks.json")
report = compare(replay, cloud=MockAdapter("cloud"), device=WaitOnly())
print(report["runs"]["on-device"]["metrics"])
```

## Adapter contract

- Set `name` to a reproducible identifier and `deployment` to `"cloud"` or `"on-device"`. Construct model weights or service clients before running.
- In `reset()` clear task-specific context, previous decisions and remote conversation state. The same frame ID can occur in another task.
- In `predict(observation)` consume the current PNG bytes and task context. Use `observation.recall` to identify a prior frame being queried. Return only after the response is ready. Set network timeouts in service adapters and surface failures.
- Use the exact strings from `observation.steps`. A cue requires a finite confidence in the closed interval [0, 1]. Return normalized box and task-relative span **tuples**. Omitted geometry receives zero credit.
- To abstain, return `Prediction()`. To answer a memory probe while withholding a new cue, return `Prediction(recalled_step=previous_label)`. Never emit a recall label without a probe.

For example, the following illustrates the output shape for an **invented synthetic prediction**, not a model result:

```python
Prediction(
    step="turn_cue",
    confidence=0.7,
    span_ms=(550, 1000),
    box=(0.06, 0.24, 0.26, 0.74),
    recalled_step="filler_cap",
)
```

Do not load the manifest inside an adapter. Use a separate process or isolated service when stronger separation of references is needed. The harness does not authorize uploading images. Only send approved frames to external providers; keep access tokens and raw service logs out of reports.
