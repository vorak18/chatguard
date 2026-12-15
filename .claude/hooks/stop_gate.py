"""Stop gate: the session cannot end while its changes break tests or touch frozen files.

Checks only the languages that changed relative to main (plus uncommitted work),
and skips the run when nothing changed since the last green gate.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys

from hooklib import (
    CONTRACT_RE,
    GOLDEN_RE,
    ROOT,
    STATE_DIR,
    block,
    git,
    is_git_repo,
    read_event,
    unlocked,
)

MAX_BLOCKS = 3
STATE_FILE = STATE_DIR / "stop_gate.json"


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        STATE_FILE.unlink()
        return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def lines(cp: subprocess.CompletedProcess[str]) -> set[str]:
    return {line.strip() for line in cp.stdout.splitlines() if line.strip()}


def has_main() -> bool:
    return git("rev-parse", "--verify", "--quiet", "refs/heads/main").returncode == 0


def has_head() -> bool:
    return git("rev-parse", "--verify", "--quiet", "HEAD").returncode == 0


def changed_files() -> set[str]:
    out: set[str] = set()
    for line in git("status", "--porcelain=v1", "-uall").stdout.splitlines():
        path = line[3:]
        out.add(path.split(" -> ")[-1].strip('"'))
    if has_main() and has_head():
        out |= lines(git("diff", "--name-only", "main...HEAD"))
    return out


def frozen_violations() -> list[str]:
    modified: set[str] = set()
    if has_head():
        modified |= lines(git("diff", "--name-only", "--diff-filter=MDR", "HEAD"))
    if has_main() and has_head():
        modified |= lines(git("diff", "--name-only", "--diff-filter=MDR", "main...HEAD"))
    problems = []
    if not unlocked("GOLDEN"):
        problems += [f"golden file modified: {p}" for p in sorted(modified) if GOLDEN_RE.search(p)]
    if not unlocked("CONTRACTS") and has_main():
        for p in sorted(changed_files()):
            if not CONTRACT_RE.search(p):
                continue
            on_main = git("cat-file", "-e", f"main:{p}").returncode == 0
            if not on_main or git("diff", "--quiet", "main", "--", p).returncode != 0:
                problems.append(f"frozen contract changed vs main: {p}")
    return problems


def fingerprint() -> str:
    h = hashlib.sha256()
    h.update(git("rev-parse", "HEAD").stdout.encode())
    h.update(git("diff", "HEAD").stdout.encode())
    for line in sorted(git("ls-files", "--others", "--exclude-standard").stdout.splitlines()):
        p = ROOT / line
        h.update(line.encode())
        if p.is_file() and p.stat().st_size < 1_000_000:
            h.update(p.read_bytes())
    return h.hexdigest()


def run(cmd: list[str], timeout: int = 800, ok: tuple[int, ...] = (0,)) -> str | None:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"$ {' '.join(cmd)}\ntimed out after {timeout}s"
    if p.returncode in ok:
        return None
    tail = (p.stdout + p.stderr).strip()[-4000:]
    return f"$ {' '.join(cmd)}  (exit {p.returncode})\n{tail}"


def go_checks() -> list[str]:
    if not (ROOT / "go.mod").exists():
        return []
    if not shutil.which("gcc") or subprocess.run(
        ["go", "env", "CGO_ENABLED"], capture_output=True, text=True
    ).stdout.strip() != "1":
        return ["go test -race needs CGO_ENABLED=1 and gcc on PATH; fix the environment, do not drop -race."]
    failures = [run(["go", "vet", "./..."]), run(["go", "test", "-race", "-short", "-count=1", "./..."])]
    return [f for f in failures if f]


def py_checks() -> list[str]:
    if not (ROOT / "pyproject.toml").exists():
        return []
    if not shutil.which("uv"):
        return ["uv not found on PATH; run make setup."]
    targets = [d for d in ("ml", "benchmarks") if (ROOT / d).is_dir()]
    failures = [
        run(["uv", "run", "--frozen", "ruff", "check", *targets]),
        run(["uv", "run", "--frozen", "mypy", *targets]),
        # pytest exit 5 means no tests were collected for the marker set.
        run(["uv", "run", "--frozen", "pytest", "-q", "-m", "not slow and not gpu"], ok=(0, 5)),
    ]
    return [f for f in failures if f]


def main() -> None:
    event = read_event()
    if not is_git_repo():
        sys.exit(0)

    state = load_state()
    session = event.get("session_id", "unknown")
    problems = frozen_violations()

    fp = fingerprint()
    if not problems and state.get("last_green") == fp:
        sys.exit(0)

    changed = changed_files()
    if not problems:
        if any(p.endswith((".go", "go.mod", "go.sum")) for p in changed):
            problems += go_checks()
        if any(p.endswith((".py", "pyproject.toml", "uv.lock")) for p in changed):
            problems += py_checks()

    if not problems:
        state["last_green"] = fp
        state.pop(session, None)
        save_state(state)
        sys.exit(0)

    blocks = state.get(session, 0) + 1 if event.get("stop_hook_active") else 1
    state[session] = blocks
    save_state(state)
    if blocks > MAX_BLOCKS:
        print(json.dumps({
            "systemMessage": f"Stop gate is still red after {MAX_BLOCKS} attempts. The session ended with failing "
                             "checks; do not merge this branch. Run make test and make lint to see them."
        }))
        sys.exit(0)
    block(
        "Stop gate failed. Fix the implementation until these pass; do not weaken tests, skip them, "
        "or edit golden/contract files.\n\n" + "\n\n".join(problems)
    )


if __name__ == "__main__":
    main()
