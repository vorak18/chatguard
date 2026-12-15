"""PreToolUse guard: frozen contracts, committed golden files, secrets, commit hygiene."""

from __future__ import annotations

import re
import sys

from hooklib import CONTRACT_RE, GOLDEN_RE, block, read_event, rel, tracked_in_head, unlocked

WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}

GOLDEN_MSG = (
    "BLOCKED: {path} is a committed golden file. Golden expectations are fixed before the "
    "implementation; fix the code, not the expectation. If you believe the golden case itself "
    "is wrong, stop and explain the case to the human. They can restart the session with "
    "CHATGUARD_UNLOCK_GOLDEN=1."
)
CONTRACT_MSG = (
    "BLOCKED: {path} is a frozen contract (proto/api/benchmark schema). Stop and describe to the "
    "human which field or rule you need and why. They can restart the session with "
    "CHATGUARD_UNLOCK_CONTRACTS=1."
)

SECRET_RE = re.compile(
    r"(^|[\s/\\'\"=])\.env(?!\.?(example|sample))(\.[\w-]+)?\b|\.kaggle[/\\]|kaggle\.json|id_rsa|id_ed25519|"
    r"\.aws[/\\]credentials|\.config[/\\]gh[/\\]hosts",
    re.IGNORECASE,
)
MUTATING_RE = re.compile(
    r"(>{1,2}|\btee\b|\bsed\b[^|;&]*\s-i|\bperl\b[^|;&]*\s-i|\bmv\b|\bcp\b|\brm\b|\btruncate\b|"
    r"\bgit\s+(checkout|restore|rm|mv|apply|am|stash\s+pop)\b|\bpatch\b|open\([^)]*['\"][wa])"
)
PATH_TOKEN_RE = re.compile(r"[\w./\\-]*(testdata[/\\]golden|benchmarks[/\\]golden|proto[/\\]|api[/\\][\w.-]+\.schema\.json|benchmarks[/\\]schema)[\w./\\-]*")

COMMIT_RE = re.compile(r"\bgit\b(\s+-c\s+\S+)*\s+commit\b")
COMMIT_FORBIDDEN = re.compile(
    r"(co-authored-by|generated (with|by)|\bclaude\b|anthropic|chatgpt|openai|copilot|\bgemini\b|\bllm\b|\bai\b|🤖)",
    re.IGNORECASE,
)
HOOKSPATH_RE = re.compile(r"\bgit\s+config\b.*\bcore\.hookspath\b(?!\s+\.githooks\s*($|[;&|]))", re.IGNORECASE)


def check_write(tool: str, inp: dict, cwd: str | None) -> None:
    path = rel(inp.get("file_path") or inp.get("notebook_path"), cwd)
    if path is None:
        return
    if CONTRACT_RE.search(path) and not unlocked("CONTRACTS"):
        block(CONTRACT_MSG.format(path=path))
    if GOLDEN_RE.search(path) and tracked_in_head(path) and not unlocked("GOLDEN"):
        block(GOLDEN_MSG.format(path=path))


def check_bash(cmd: str) -> None:
    if SECRET_RE.search(cmd):
        block("BLOCKED: the command references a secrets file (.env, kaggle.json, ssh/aws/gh credentials). "
              "Secrets are read by the human only.")

    # fd duplication and /dev/null redirects are not writes to a file in the repo.
    without_fd_redirects = re.sub(r"\d?>&\d|&>\s*/dev/null|\d?>\s*/dev/null", "", cmd)
    if MUTATING_RE.search(without_fd_redirects):
        for m in PATH_TOKEN_RE.finditer(cmd):
            token = m.group(0).replace("\\", "/").lstrip("./")
            if CONTRACT_RE.search(token) and not unlocked("CONTRACTS"):
                block(CONTRACT_MSG.format(path=token))
            if GOLDEN_RE.search(token) and tracked_in_head(token) and not unlocked("GOLDEN"):
                block(GOLDEN_MSG.format(path=token))

    if HOOKSPATH_RE.search(cmd):
        block("BLOCKED: core.hooksPath must stay .githooks.")

    if COMMIT_RE.search(cmd):
        for segment in re.split(r"&&|\|\||;|\n", cmd):
            if COMMIT_RE.search(segment) and re.search(r"\s(--no-verify|-n)(\s|$)", segment):
                block("BLOCKED: commits must pass .githooks; --no-verify is not allowed.")
        message_part = re.sub(r"\.claude/[\w./-]*|CLAUDE\.md", "", cmd)
        bad = COMMIT_FORBIDDEN.search(message_part)
        if bad:
            block(f"BLOCKED: commit message contains '{bad.group(0)}'. Commit messages are one-line "
                  "Conventional Commits with no tool attribution or AI mentions.")


def main() -> None:
    event = read_event()
    tool = event.get("tool_name", "")
    inp = event.get("tool_input") or {}
    cwd = event.get("cwd")
    if tool in WRITE_TOOLS:
        check_write(tool, inp, cwd)
    elif tool == "Bash":
        check_bash(inp.get("command", ""))
    sys.exit(0)


if __name__ == "__main__":
    main()
