import sys
from pathlib import Path

# buf writes imports rooted at gen/python (`from chatguard.v1 import ...`).
sys.path.append(str(Path(__file__).resolve().parents[1] / "gen" / "python"))
