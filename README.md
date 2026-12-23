# Procedural Vision Bench

[![CI](https://github.com/SmartWorker08/procedural-vision-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/SmartWorker08/procedural-vision-bench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-326891)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-08786e)](LICENSE)
[![Protocol](https://img.shields.io/badge/Protocol-v1-253d50)](docs/protocol.md)
[![Data](https://img.shields.io/badge/Examples-synthetic-ffae35)](examples/synthetic/)

**Same task. Same frames. How much reasoning survives the move from cloud to glasses?**

[Moto Vision Lab](https://motovisionlab.com) is an independent AI research lab. This repository is our open evaluation harness for comparing procedural decisions under different computational budgets.

| Locate the cap | Interpret the turn cue |
| :---: | :---: |
| ![Synthetic car schematic with a ring around the filler cap](examples/synthetic/frames/car-0.png) | ![The same synthetic cap marked with a directional arrow](examples/synthetic/frames/car-1.png) |

The target stays put. The action changes. A system can point at exactly the right part and still give the wrong guidance. The benchmark scores the decision and its placement together, then checks what the system remembers when the scene changes.

**Available now:** offline Python harness, annotated synthetic PNGs, local mock adapters and a motion simulation. No trained weights, real repair footage, device measurements or model rankings are included.

[Run the example](#quickstart) · [Evaluation protocol](docs/protocol.md) · [Task schema](src/procedural_vision_bench/task.schema.json) · [Build an adapter](docs/adapters.md)

## Research question

> How can we transfer the reasoning capabilities of frontier multimodal models into lightweight, real-time, spatially grounded AI systems that understand, predict and guide complex physical procedures under severe computational constraints?

| Research area | Experiment to pursue |
| --- | --- |
| **01 · Reading an action** | Keep the frame budget fixed. Move one sample past the decisive moment and check whether the answer changes. |
| **02 · From cloud to glasses** | Teach a smaller model when to act and when to wait. Test the distinction on unfamiliar tasks. |
| **03 · Remembering earlier steps** | Hide a part, rearrange the tools and bring the part back. Check which earlier action the model recalls. |
| **04 · Placing a cue** | Follow a moving target through a direction change. Measure when a delayed marker leaves the part. |
| **05 · Testing the limits** | Vary compute, energy and frame budgets independently to find where decisions start to break down. |

## Quickstart

From the repository root with Python 3.10 or later:

```sh
python -m venv .venv
# Activate: source .venv/bin/activate (bash) or .\.venv\Scripts\Activate.ps1 (PowerShell)
python -m pip install -e ".[dev]"
pvbench eval examples/synthetic/tasks.json
python -m pytest -q
```

After installation the example needs no network, API key or GPU. Use `python -m procedural_vision_bench` in place of `pvbench` if preferred. To save the JSON report, supply an unused filename:

```sh
pvbench eval examples/synthetic/tasks.json --output report.json
```

Open `runs.cloud.records` and compare car frames `f0` and `f1`. The mock reads the highlighted region's position, so it repeats `filler_cap` when the arrow appears. At `f3` it is asked about `f1`. Its earlier mistake surfaces again in recall. Both deployment labels run the same toy code locally; timing differences here are noise, not evidence about hardware.

## Vehicle repair study

The lab's [workshop demonstration](https://motovisionlab.com/#demo) explores six visual cues on prepared views. This repository recreates the **cue vocabulary** in original synthetic schematics, not repair instructions.

| Car | Motorcycle |
| --- | --- |
| Oil filler cap | Rear axle nut |
| Turn cue on the cap | Chain adjuster |
| Dipstick handle | Sprocket bolt |
| ![Synthetic dipstick cue](examples/synthetic/frames/car-3.png) | ![Synthetic chain adjuster cue](examples/synthetic/frames/motorcycle-2.png) |

**Oil-cap marker test · 01A** — Replay the lab's known motion path. Compare holding the last delayed position with extrapolating from two delayed positions. Try zero delay as a control, then inspect how often prediction makes placement worse.

```sh
pvbench marker --delay-ms 0
pvbench marker --delay-ms 240
```

This [separate simulation](docs/protocol.md#oil-cap-marker-test-01a) measures drift relative to image width. It assumes exact past positions and never runs a detector.

## Paired evaluation

One manifest fixes the prompts, step vocabularies, timestamps and PNG bytes. Each adapter receives only the current observation and can maintain its own history. References stay on the scoring side.

```mermaid
flowchart LR
    A["Manifest + PNGs"] --> B["Validate and fingerprint"]
    B --> C["Ordered observations"]
    C --> D["Cloud adapter"]
    C --> E["On-device adapter"]
    D --> F["Decisions + elapsed time"]
    E --> F
    B --> G["Reference labels"]
    G --> H["Score each run"]
    F --> H
    H --> I["Paired JSON report"]
```

| Measure | What earns credit |
| --- | --- |
| Step accuracy | Name the correct action when the evidence supports one. |
| Temporal localization | Match its observed interval using temporal intersection over union (IoU). |
| Spatial grounding | Overlap the annotated region using bounding-box IoU. |
| Abstention & calibration | Withhold unsupported cues and assign realistic confidence to issued ones. |
| Latency | Return a completed decision promptly; report median and p95 in milliseconds. |
| Memory consistency | Recall an earlier step against its reference, even after an interruption. |

Wrong steps get zero localization credit. Unavailable metrics are `null`, never fabricated zeros. The [protocol](docs/protocol.md) defines denominators, timing boundaries and how these measures relate to the lab's broader research plan.

## Roadmap

- [ ] Integrate real cloud and on-device adapters with documented runtime configurations.
- [ ] Design consented repair recordings with occlusion, interruption and held-out procedures.
- [ ] Extend exact-step labels to multiple valid next actions and explicit object-state changes.
- [ ] Evaluate teacher-to-student transfer across frame budgets and unseen tasks.
- [ ] Add synchronized energy measurements and display-level cue timing before comparing hardware.

## Contributing

Start with the [contribution guide](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md). Small, reproducible counterexamples to a metric are especially welcome.

## Citation

If you use the software, cite the repository and include the evaluated commit in your experiment notes.

```bibtex
@misc{steckel_procedural_vision_bench,
  author       = {Steckel, Adam},
  title        = {Procedural Vision Bench},
  howpublished = {Moto Vision Lab, open-source software},
  url          = {https://github.com/SmartWorker08/procedural-vision-bench}
}
```

## Contact

**Adam Steckel** · Founder, [Moto Vision Lab](https://motovisionlab.com) · [@SmartWorker08](https://github.com/SmartWorker08) · [adam@motovisionlab.com](mailto:adam@motovisionlab.com)

Released under the [Apache License 2.0](LICENSE).
