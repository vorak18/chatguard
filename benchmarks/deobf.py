"""Runs the production cmd/deobf binary over a batch of texts."""

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ml.data.normalize import DeobfError

EXE = ".exe" if sys.platform == "win32" else ""
DEFAULT_BINARY = Path("var/bin") / f"deobf{EXE}"


def run_deobf(binary: Path, texts: Sequence[str], *flags: str) -> list[dict[str, Any]]:
    """One output record per text, in order. flags are those of cmd/deobf, e.g. --profanity."""
    payload = "".join(
        json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n" for i, text in enumerate(texts)
    )
    done = subprocess.run(
        [str(binary), *flags], input=payload.encode(), capture_output=True, timeout=600, check=False
    )
    if done.returncode != 0:
        raise DeobfError(f"{binary} exited with {done.returncode}: {done.stderr.decode(errors='replace')}")
    records = [json.loads(line) for line in done.stdout.decode().split("\n") if line]
    if [record["id"] for record in records] != list(range(len(texts))):
        raise DeobfError(f"{binary} returned {len(records)} records out of order for {len(texts)} texts")
    return records


def normalize(binary: Path, texts: Sequence[str]) -> list[str]:
    return [record["text"] for record in run_deobf(binary, texts)]


def has_profanity(binary: Path, texts: Sequence[str], *, normalized: bool = True) -> list[bool]:
    flags = ["--profanity"] if normalized else ["--profanity", "--no-normalize"]
    return [bool(record["profanity"]) for record in run_deobf(binary, texts, *flags)]
