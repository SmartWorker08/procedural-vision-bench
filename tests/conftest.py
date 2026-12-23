from pathlib import Path

import pytest

from procedural_vision_bench import load_replay


@pytest.fixture(scope="session")
def manifest():
    return Path(__file__).resolve().parents[1] / "examples" / "synthetic" / "tasks.json"


@pytest.fixture(scope="session")
def replay(manifest):
    return load_replay(manifest)
