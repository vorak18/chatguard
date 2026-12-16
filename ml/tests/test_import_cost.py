"""What merely importing the server and the tests drags in.

Loading torch takes tens of seconds, and pytest imports every test module to collect it, slow tests
included. A module-level import anywhere below puts that cost on the fast suite.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

IMPORT_EVERYTHING = """
import importlib, pathlib, sys
import ml.server.__main__
for path in sorted(pathlib.Path("ml/tests").glob("test_*.py")):
    importlib.import_module(f"ml.tests.{path.stem}")
print(sorted({"torch", "transformers"} & set(sys.modules)))
"""


def test_server_and_test_modules_do_not_import_torch() -> None:
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "gen" / "python")])}
    done = subprocess.run(
        [sys.executable, "-c", IMPORT_EVERYTHING],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
