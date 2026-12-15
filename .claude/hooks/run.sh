#!/usr/bin/env bash
# Launches a stdlib-only hook script with whatever Python is on this machine.
# On Windows the first "python" on PATH is often the Microsoft Store stub, which
# exits silently, so the py launcher is tried before python3/python.
set -euo pipefail

root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
script="$root/.claude/hooks/$1.py"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1

if command -v py >/dev/null 2>&1; then
  exec py -3 "$script"
fi
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys; sys.exit(sys.version_info < (3, 10))" 2>/dev/null; then
    exec "$candidate" "$script"
  fi
done
echo "hook $1: no Python 3.10+ found on PATH" >&2
exit 2
