"""Scan sources, docs and commit messages for the patterns banned in human-craft.md.

Usage: scan.py [paths...] [--no-git]
Exit code 1 when anything is found, so it can gate a merge.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SKIP_DIRS = {".git", ".venv", "var", "gen", ".claude", ".orchestration", "node_modules", "__pycache__", ".mypy_cache", ".ruff_cache"}
SKIP_FILES = {"CLAUDE.md"}
CODE_EXT = {".go", ".py"}
DOC_EXT = {".md"}

BANNED_WORDS = re.compile(
    r"\b(robust(ly|ness)?|seamless(ly)?|comprehensive(ly)?|cutting[- ]edge|state[- ]of[- ]the[- ]art|"
    r"powerful|leverag(e|es|ed|ing)|delv(e|es|ing)|empower(s|ed|ing)?|unleash(es|ed|ing)?|"
    r"elevat(e|es|ed|ing)|streamlin(e|es|ed|ing)|blazing(ly)?|game[- ]changer|revolutionary|holistic|"
    r"мощн\w*|передов\w*|бесшовн\w*|комплексн\w*|инновационн\w*|революционн\w*|непревзойдённ\w*)\b",
    re.IGNORECASE,
)
EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿⭐✅❌]")
COMMENT_GO = re.compile(r"^\s*//\s?(.*)$")
COMMENT_PY = re.compile(r"^\s*#\s?(.*)$")
WHAT_COMMENT = re.compile(
    r"^(step \d+\b|initiali[sz]e\b|create (a |the )?new\b|return(s)? (the )?result|loop (over|through)\b|"
    r"increment\b|set ?up\b|call(s)? \w+\(?\)?$|check if\b|define\b|import(s)?\b|helper(s)?$|main function)",
    re.IGNORECASE,
)
DECORATIVE = re.compile(r"^\s*(//|#|/\*)\s*([-=*#~_]{4,}|region\b|endregion\b)")
AUTHOR_NOTE = re.compile(
    r"\b(for simplicity|simplified (version|implementation)|in a real (system|implementation|world|app)|"
    r"placeholder|todo:? implement|implement me|not implemented yet|as an ai|as requested)\b",
    re.IGNORECASE,
)
COMMENTED_CODE_GO = re.compile(r"^\s*//\s*(if |for |return\b|func |var |fmt\.|log\.|err :?= ).*[;{)]?\s*$")
COMMENTED_CODE_PY = re.compile(r"^\s*#\s*(def |class |return\b|import |from \S+ import|print\(|for \w+ in )")
DOC_OPENERS = re.compile(
    r"^(в данном разделе|стоит отметить|важно понимать|in this section|it'?s worth noting|"
    r"let'?s dive|in today'?s)",
    re.IGNORECASE,
)

COMMIT_SUBJECT = re.compile(
    r"^(feat|fix|test|refactor|perf|docs|build|ci|chore|revert)(\([a-z0-9-]+\))?!?: [a-z0-9].{0,70}$"
)
COMMIT_FORBIDDEN = re.compile(
    r"(co-authored-by|generated (with|by)|\bclaude\b|anthropic|chatgpt|openai|copilot|\bgemini\b|\bllm\b|\bai\b|\bgpt\b)",
    re.IGNORECASE,
)


def iter_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_file():
            out.append(p)
            continue
        for f in p.rglob("*"):
            if not f.is_file() or f.name in SKIP_FILES:
                continue
            if any(part in SKIP_DIRS for part in f.relative_to(ROOT).parts):
                continue
            if f.suffix in CODE_EXT | DOC_EXT:
                out.append(f)
    return sorted(out)


def scan_file(f: Path) -> list[str]:
    rel = f.relative_to(ROOT).as_posix()
    found: list[str] = []
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as e:
        return [f"{rel}: not valid UTF-8 ({e})"]

    def hit(n: int, kind: str, text: str) -> None:
        found.append(f"{rel}:{n}: {kind}: {text.strip()[:100]}")

    if f.suffix in DOC_EXT:
        in_code = False
        for n, line in enumerate(lines, 1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            line = re.sub(r"`[^`]*`", "", line)
            if BANNED_WORDS.search(line):
                hit(n, "banned word", line)
            if EMOJI.search(line):
                hit(n, "emoji", line)
            if "!" in line.replace("![", "").replace("<!--", "") and not line.lstrip().startswith(("|", "<")):
                hit(n, "exclamation mark", line)
            if DOC_OPENERS.search(line.lstrip("#>*- ").strip()):
                hit(n, "filler opener", line)
        return found

    comment_re = COMMENT_GO if f.suffix == ".go" else COMMENT_PY
    code_re = COMMENTED_CODE_GO if f.suffix == ".go" else COMMENTED_CODE_PY
    for n, line in enumerate(lines, 1):
        if DECORATIVE.search(line):
            hit(n, "decorative separator", line)
            continue
        m = comment_re.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        if body.startswith(("go:", "nolint", "type:", "noqa", "SAFETY:", "!", "-*-")):
            continue
        if WHAT_COMMENT.search(body):
            hit(n, "comment restates code", line)
        if AUTHOR_NOTE.search(body):
            hit(n, "author note", line)
        if code_re.match(line):
            hit(n, "commented-out code", line)
        if BANNED_WORDS.search(body):
            hit(n, "banned word in comment", line)
        if EMOJI.search(body):
            hit(n, "emoji in comment", line)
    return found


def scan_commits() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "log", "--format=%h%x1f%s%x1f%b%x1e"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        return [f"git log failed: {e}"]
    found: list[str] = []
    for rec in filter(None, (r.strip() for r in out.split("\x1e"))):
        sha, subject, body = (rec.split("\x1f") + ["", ""])[:3]
        if subject.startswith("Merge "):
            continue
        if not COMMIT_SUBJECT.match(subject):
            found.append(f"commit {sha}: subject not Conventional Commits or over 72 chars: {subject}")
        if COMMIT_FORBIDDEN.search(subject + "\n" + body) or EMOJI.search(subject + body):
            found.append(f"commit {sha}: tool attribution or emoji: {subject}")
        if len([b for b in body.splitlines() if b.strip()]) > 3:
            found.append(f"commit {sha}: body longer than 3 lines")
    return found


def main(argv: list[str]) -> int:
    no_git = "--no-git" in argv
    args = [a for a in argv if a != "--no-git"]
    paths = [ROOT / a for a in args] if args else [ROOT]
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"no such path: {', '.join(map(str, missing))}", file=sys.stderr)
        return 2
    findings: list[str] = []
    for f in iter_files(paths):
        findings.extend(scan_file(f))
    if not no_git and (ROOT / ".git").exists():
        findings.extend(scan_commits())
    for line in findings:
        print(line)
    print(f"{len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
