# Paired replay protocol · v1

[Overview](../README.md) / [Manifest schema](../src/procedural_vision_bench/task.schema.json) / [Adapter guide](adapters.md)

The unit of comparison is a decision at a specified task time. Both systems see the same evidence. Each is evaluated against the reference annotations, **not against the other system**. Agreement with a cloud model alone would reward shared mistakes.

## Construct a replay

Use the [synthetic example](../examples/synthetic/tasks.json) as a template. A manifest has `version: 1`, an explicit `synthetic` flag and a nonempty `tasks` array. Give each task a unique ID, a prompt, a unique vocabulary of possible `steps` and ordered `frames`. Steps are alternatives, not an instruction to perform them in list order.

A frame record might look like this synthetic example:

```json
{
  "id": "f1",
  "png": "frames/car-1.png",
  "at_ms": 1000,
  "recall": "f0",
  "target": {
    "step": "turn_cue",
    "span_ms": [600, 1000],
    "box": [0.06666666666666667, 0.25, 0.26666666666666666, 0.75]
  }
}
```

- **Frame:** Use an opaque ID unique within the task. Select one static PNG under the manifest directory. Use nonnegative, strictly increasing integer timestamps in milliseconds from task start. Do not encode labels in IDs, metadata or prompts.
- **Evidence:** Annotate the active step, the observed portion of its interval `[start, end)` and its target region. Require `0 ≤ start < end ≤ at_ms`. Never include unseen future duration. A span is a reference for the observed action up to a query, not a forecast.
- **Coordinates:** `[x_min, y_min, x_max, y_max]` are image-edge coordinates divided by width and height, with top-left origin, x rightward and y downward. Both dimensions must be positive and contained in the unit square. Undo model crops and padding before returning a box.
- **Insufficient evidence:** Set `target` to JSON `null` when the desired response is to wait. A missing annotation is not an abstention label. Exclude unreviewed examples.
- **Memory:** Optional `recall` asks for the step at an earlier, answerable frame in the same task. The harness resolves its ground truth privately. The probe can be answered independently of the current cue.

The loader applies JSON Schema Draft 2020-12 and cross-record checks before inference. It freezes the observations in host memory. SHA-256 covers the sorted-key compact JSON followed by the ordered binary SHA-256 digests of the PNGs. Whitespace-only JSON edits do not affect the fingerprint. Changing labels or frame bytes does.

## Run conditions

1. Freeze the manifest, frame selection and preprocessing policy. Keep held-out labels unavailable to model developers during tuning. Use only inputs approved for both deployments.
2. Instantiate independent adapters. The runner executes cloud then on-device, resetting state before each task. Calls are synchronous and serial. Task time comes from the manifest, not from sleeping between frames. Late answers do not skip frames.
3. Give each adapter the same prompt, vocabulary, frame ID, time, PNG bytes and optional recall ID. No future inputs or gold history are passed through the interface. An adapter may store past observations and its own decisions within the task. This is an interface contract, not a sandbox.
4. Return a step and confidence, optionally a span and box, or explicitly abstain. Invalid predictions abort the run. Do not silently drop exceptions, substitute answers, or treat a failed service request as a deliberate abstention.
5. Preserve the report and compare matched `(task_id, frame_id)` records. Scores are micro-averages over eligible decisions, so longer tasks contribute more. No composite ranking is computed.

## Six measures

All rates and overlaps are fractions. A missing denominator produces JSON `null`. Counts accompany each run: frames, answerable frames, insufficient frames, issued cues and recall probes.

| JSON field | Definition | Direction |
| --- | --- | --- |
| `step_accuracy` | Exact step matches divided by answerable frames. An abstention on those frames is a miss. | Higher |
| `temporal_iou` | Mean intersection length divided by union length **per interval pair**, over answerable frames. | Higher |
| `spatial_iou` | Mean intersection area divided by union area **per box pair**, over answerable frames. | Higher |
| `uncertainty` | Three complementary quantities below. | Read jointly |
| `latency_ms` | Median and nearest-rank p95 of completed calls, including abstentions. | Lower at comparable quality |
| `memory_consistency` | Exact matches to the earlier reference step divided by probes. Missing recall scores zero. | Higher |

For both IoUs compute the ratio separately for each eligible frame, then average. A wrong step, abstention or missing geometry earns zero for the affected metric. A correct box cannot compensate for a wrong action. A repeated earlier mistake does not earn recall credit.

### Abstention and calibration

- `abstention_rate` = decisions without a step / all frames. Always read it beside step accuracy.
- `unsupported_cue_rate` = issued cues on insufficient evidence / all insufficient frames.
- `issued_brier` = mean squared difference between confidence and binary step correctness **over issued cues only**. Correctness is zero on insufficient frames, even if a guess might later prove plausible. Confidence predicts exact step correctness, not IoU. Lower is better; this score reflects discrimination as well as calibration.

A system that always waits avoids unsupported cues but misses every answerable step. It has no issued-cue Brier score. Compare calibration at similar issuance rates.

### Timing and reproducibility

The monotonic host clock brackets `predict`. Decoding, preprocessing, transport, inference and postprocessing inside that call count. Synchronize asynchronous accelerators before returning. Model construction, task reset, file loading, scoring and display rendering are excluded. The first call counts. For p95 take sorted rank `ceil(0.95 × n)`, starting at rank one.

Record the commit, replay fingerprint, adapter and model revisions, prompts, sampling settings, history policy, precision, hardware, runtime, power mode, network conditions, warm-up policy and repetitions. Control cache state and thermal drift. This runner uses fixed deployment order; counterbalance order in separate controlled trials before making comparative timing claims. A mock run is a functional check only.

## Oil-cap marker test 01A

`pvbench marker --delay-ms 240` reproduces the lab's analytical motion exercise independently of the frame harness. The trajectory repeats every six seconds and is sampled at 60 Hz. For time `t` in milliseconds and `a = 2πt / 6000`, displacement in image widths is:

```text
p(t) = (0.118 sin(a) + 0.016 sin(3a), 0.046 cos(2a))
h    = 1000 / 60
hold = p(t - delay)
pred = hold + (hold - p(t - delay - h)) × delay / h
```

Use periodic history before time zero. Over one cycle compare each estimate with `p(t)` using Euclidean distance as a percentage of image width. Report both means and how often extrapolation is strictly worse. Delay is fixed between 0 and 600 ms. There is no detector, occlusion, sensor noise or network jitter. This exercise cannot establish headset accuracy.

## Relationship to the lab studies

The [lab's proposed comparisons](https://motovisionlab.com/#benchmarks) include spatial drift, step order, object memory, energy per correct decision, uncertainty and response time. This software operationalizes a narrower frame-level task. It adds interval IoU, uses exact-step labels and probes prior actions rather than arbitrary object state. Adapter latency is not motion-to-display latency. Energy, alternative valid next steps, full state tracking and physical display tests require additional annotations or instrumentation and remain roadmap items.
