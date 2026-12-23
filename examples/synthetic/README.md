# Synthetic example only

Every PNG, timestamp, interval, box and memory probe here is generated for exercising the harness. These are schematic icons, not workshop captures, model outputs or field observations. Do not use the example to estimate real-world performance.

| Task | Active region | Interruption | Recall probe |
| --- | --- | --- | --- |
| Car | Filler cap → directional arrow on that cap → dipstick | Ring disappears before the dipstick | Recall the cap, then the turn cue |
| Motorcycle | Axle nut → adjuster → sprocket bolt | Ring disappears after the axle nut | Recall the nut, then the adjuster |

The generator places an amber ring around a synthetic target. The target box marks the inner region, not the ring. The mock thresholds the red channel, picks a step by horizontal position, and uses the interval since the last frame. Its fixed confidence is arbitrary. It has no understanding of mechanical components.

Regenerate from the repository root after installing the package:

```sh
python examples/synthetic/generate.py
pvbench eval examples/synthetic/tasks.json
```

Generation replaces the fixture files. PNG encodings can differ across Pillow versions; use the committed bytes for paired runs.
