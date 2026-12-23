# Contributing to Procedural Vision Bench

A strong contribution makes a comparison easier to reproduce or a failure easier to see. A tiny synthetic case where the wrong action receives credit is a good starting point.

## Development

Use Python 3.10+ and an activated virtual environment. From the repository root:

```sh
python -m pip install -e ".[dev]"
ruff format .
ruff check .
python -m pytest -q
pvbench eval examples/synthetic/tasks.json
pvbench marker --delay-ms 0
```

## Before opening a pull request

1. Explain the behavior being changed and why it matters for paired comparisons. Discuss protocol or schema changes in an issue before implementing them.
2. Add a minimal regression test. For a metric, include its denominator, an explicit expected value and the empty-case behavior. For an adapter, exercise reset and abstention without requiring credentials in CI.
3. Keep the [protocol](docs/protocol.md), packaged [schema](src/procedural_vision_bench/task.schema.json) and examples aligned. Call out incompatible changes and whether earlier reports remain comparable.
4. Include the commands you ran and their outcomes. Separate observed results from hypotheses and simulations. Never present mock timings as measurements of a cloud service or wearable.
5. Submit only material you can license under Apache-2.0. Use synthetic fixtures by default. Do not include private recordings, license plates, faces, credentials, raw service logs or proprietary weights.

Keep changes focused. Contributions follow the [code of conduct](CODE_OF_CONDUCT.md) and the [project license](LICENSE). Send sensitive concerns privately to [Adam Steckel](mailto:adam@motovisionlab.com).
