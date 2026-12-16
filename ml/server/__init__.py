"""gRPC inference server."""

import sys
from pathlib import Path

# The buf-generated stubs import each other as `chatguard.v1`, so their root has to be on the path.
sys.path.append(str(Path(__file__).resolve().parents[2] / "gen" / "python"))
