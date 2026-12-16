import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("module", ["adversarial", "bench_quality", "load", "plots"])
def test_module_starts_the_way_make_runs_it(module: str) -> None:
    # pytest puts gen/python on sys.path; `python -m benchmarks.*` has to find the stubs by itself.
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-m", f"benchmarks.{module}", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
