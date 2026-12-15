"""PostToolUse: format the edited file and run the cheap per-package checks.

Exit 2 shows stderr to Claude (the edit has already happened), so findings are
fixed in the same turn instead of piling up until the Stop gate.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from hooklib import ROOT, read_event, rel

TIMEOUT = 170


def run(cmd: list[str]) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return 1, f"{' '.join(cmd)}: timed out after {TIMEOUT}s"
    return p.returncode, (p.stdout + p.stderr).strip()


def missing(tool: str) -> None:
    # Exit 1: a non-blocking error the human sees. make doctor is the place that fails hard.
    print(f"post_edit: {tool} not found; run `make setup` / `make doctor`.", file=sys.stderr)
    sys.exit(1)


def check_go(path: str) -> list[str]:
    if not shutil.which("gofmt"):
        missing("gofmt")
    problems: list[str] = []
    code, out = run(["gofmt", "-w", path])
    if code:
        problems.append(f"gofmt:\n{out}")
        return problems
    if (ROOT / "go.mod").exists():
        pkg = "./" + (Path(path).parent.as_posix() or ".")
        code, out = run(["go", "vet", pkg])
        if code:
            problems.append(f"go vet {pkg}:\n{out}")
    return problems


def check_py(path: str) -> list[str]:
    if not (ROOT / "pyproject.toml").exists():
        return []
    if not shutil.which("uv"):
        missing("uv")
    problems: list[str] = []
    code, out = run(["uv", "run", "--frozen", "ruff", "format", path])
    if code:
        problems.append(f"ruff format:\n{out}")
    code, out = run(["uv", "run", "--frozen", "ruff", "check", path])
    if code:
        problems.append(f"ruff check:\n{out}")
    return problems


def check_proto() -> list[str]:
    if not (ROOT / "buf.yaml").exists():
        return []
    code, out = run(["go", "tool", "buf", "lint"])
    return [f"buf lint:\n{out}"] if code else []


def main() -> None:
    event = read_event()
    inp = event.get("tool_input") or {}
    path = rel(inp.get("file_path"), event.get("cwd"))
    if path is None or path.startswith(("gen/", "var/", ".claude/")):
        sys.exit(0)
    if path.endswith(".go"):
        problems = check_go(path)
    elif path.endswith(".py"):
        problems = check_py(path)
    elif path.endswith(".proto"):
        problems = check_proto()
    else:
        sys.exit(0)
    if problems:
        print(f"Checks failed after editing {path}. Fix the cause; do not suppress the check.\n", file=sys.stderr)
        print("\n\n".join(problems)[:6000], file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
