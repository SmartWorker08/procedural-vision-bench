"""Generate original synthetic PNG inputs and labels, without external assets."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
W, H = 480, 192
CY = H // 2
INK, EDGE, ACCENT = "#bcd9e5", "#436575", "#ffae35"


def draw_part(draw, part, x):
    def circle(r, color=INK, width=3):
        draw.ellipse((x - r, CY - r, x + r, CY + r), outline=color, width=width)

    if part == "dipstick":
        draw.rounded_rectangle((x - 20, CY - 37, x + 20, CY - 3), 14, outline=INK, width=6)
        draw.line((x, CY - 3, x, CY + 38), INK, 5)
        for y in range(CY + 17, CY + 38, 6):
            draw.line((x - 5, y, x + 5, y), INK, 2)
    elif part == "adjuster":
        draw.rounded_rectangle((x - 37, CY - 8, x + 37, CY + 8), 3, outline=INK, width=2)
        for i in range(-32, 32, 6):
            draw.line((x + i, CY + 6, x + i + 5, CY - 6), EDGE, 2)
        draw.rectangle((x + 8, CY - 21, x + 23, CY + 21), "#132331", INK, 3)
    elif part in ("axle_nut", "sprocket_bolt"):
        if part == "sprocket_bolt":
            circle(40, EDGE, 5)
            circle(31)
        draw.regular_polygon((x, CY, 35 if part == "axle_nut" else 21), 6, outline=INK, width=4)
        circle(16 if part == "axle_nut" else 8)
    elif part == "housing":
        for i in range(-26, 30, 9):
            draw.rounded_rectangle((x - 38, CY + i, x + 38, CY + i + 4), 2, fill=EDGE)
    else:
        circle(35, EDGE, 5)
        circle(27)
        draw.rounded_rectangle((x - 19, CY - 5, x + 19, CY + 5), 4, fill=INK)


def render(parts, active, turning):
    image = Image.new("RGB", (W, H), "#0c1821")
    draw = ImageDraw.Draw(image)
    for x in range(0, W, 16):
        for y in range(0, H, 16):
            draw.point((x, y), "#315163")
    for i, part in enumerate(parts):
        x = i * 160 + 80
        draw.rounded_rectangle((x - 68, 28, x + 68, 164), 20, outline="#28414e", width=2)
        draw_part(draw, part, x)
    if active is not None:
        x = active * 160 + 80
        draw.ellipse((x - 52, CY - 52, x + 51, CY + 51), outline=ACCENT, width=4)
        if turning:
            draw.polygon([(x + 42, CY + 4), (x + 63, CY + 4), (x + 52, CY - 14)], fill=ACCENT)
    return image


def make_task(vehicle, parts, steps, sequence):
    frames = []
    for i, (step, active, recall) in enumerate(sequence):
        stem = f"{vehicle}-{i}"
        png = f"frames/{stem}.png"
        render(parts, active, step == "turn_cue").save(ROOT / png)
        at = (i + 1) * 500
        target = None
        if step:
            cx = 80 + active * 160
            target = {
                "step": step,
                "span_ms": [at - 400, at],
                "box": [(cx - 48) / W, 0.25, (cx + 48) / W, 0.75],
            }
        frame = {"id": f"f{i}", "png": png, "at_ms": at, "target": target}
        if recall is not None:
            frame["recall"] = f"f{recall}"
        frames.append(frame)
    return {
        "id": vehicle,
        "prompt": f"Identify the active {vehicle} cue, or abstain if none is visible.",
        "steps": steps,
        "frames": frames,
    }


def main():
    (ROOT / "frames").mkdir(exist_ok=True)
    car = make_task(
        "car",
        ["filler_cap", "housing", "dipstick"],
        ["filler_cap", "turn_cue", "dipstick"],
        [("filler_cap", 0, None), ("turn_cue", 0, 0), (None, None, None), ("dipstick", 2, 1)],
    )
    bike = ["axle_nut", "adjuster", "sprocket_bolt"]
    motorcycle = make_task(
        "motorcycle",
        bike,
        bike,
        [
            ("axle_nut", 0, None),
            (None, None, None),
            ("adjuster", 1, 0),
            ("sprocket_bolt", 2, 2),
        ],
    )
    payload = {"version": 1, "synthetic": True, "tasks": [car, motorcycle]}
    (ROOT / "tasks.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
