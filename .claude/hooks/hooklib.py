from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
STATE_DIR = ROOT / ".claude" / "state"

GOLDEN_RE = re.compile(r"(^|/)testdata/golden/|^benchmarks/golden/")
CONTRACT_RE = re.compile(r"^proto/|^api/[^/]+\.schema\.json$|^benchmarks/schema/")


def read_event() -> dict[str, Any]:
    raw = sys.stdin.read()
    return json.loads(raw) if raw.strip() else {}


def rel(path: str | None, cwd: str | None = None) -> str | None:
    """Repo-relative POSIX path, or None when the path is outside the repo."""
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = Path(cwd or ROOT) / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None


def unlocked(name: str) -> bool:
    return os.environ.get(f"CHATGUARD_UNLOCK_{name}") == "1"


def git(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=check
    )


def is_git_repo() -> bool:
    return git("rev-parse", "--is-inside-work-tree").returncode == 0


def tracked_in_head(relpath: str) -> bool:
    if not is_git_repo():
        return False
    return git("cat-file", "-e", f"HEAD:{relpath}").returncode == 0


def block(reason: str) -> None:
    """Exit code 2: PreToolUse blocks the call, Stop keeps Claude working; stderr goes to Claude."""
    print(reason, file=sys.stderr)
    sys.exit(2)
