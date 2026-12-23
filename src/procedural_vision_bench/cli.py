"""Offline command-line entry point."""

import argparse
import json
from pathlib import Path

from .adapters import MockAdapter
from .manifest import load_replay
from .marker import simulate
from .runner import compare


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pvbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("eval", help="run both local mock adapters")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--output", type=Path, help="write a new JSON file instead of stdout")
    marker = commands.add_parser("marker", help="replay the synthetic oil-cap motion test")
    marker.add_argument("--delay-ms", type=float, default=240)

    args = parser.parse_args(argv)
    try:
        if args.command == "marker":
            report = simulate(args.delay_ms)
        else:
            report = compare(
                load_replay(args.manifest),
                cloud=MockAdapter("cloud"),
                device=MockAdapter("on-device"),
            )
            report["mode"] = "mock: local execution only"
        payload = json.dumps(report, indent=2, allow_nan=False)
        if path := getattr(args, "output", None):
            with path.open("x", encoding="utf-8") as file:
                file.write(payload + "\n")
        else:
            print(payload)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0
