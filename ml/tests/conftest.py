import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def deobf_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The production normalizer, built the same way `make data` builds it."""
    suffix = ".exe" if os.name == "nt" else ""
    binary = tmp_path_factory.mktemp("bin") / f"deobf{suffix}"
    subprocess.run(["go", "build", "-o", str(binary), "./cmd/deobf"], cwd=ROOT, check=True)
    return binary
