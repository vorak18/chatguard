"""Text normalization through the production `cmd/deobf` binary, so training sees what serving sees."""

import json
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path


class DeobfError(RuntimeError):
    pass


def deobf_version(binary: Path) -> str:
    try:
        done = subprocess.run([str(binary), "--version"], capture_output=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DeobfError(f"{binary} --version failed: {exc}") from exc
    version = done.stdout.decode("utf-8").strip()
    if not version:
        raise DeobfError(f"{binary} --version printed nothing")
    return version


def normalize_texts(binary: Path, texts: Sequence[str]) -> list[str]:
    """Streams texts as JSONL through deobf and returns the normalized texts in input order.

    A writer thread feeds stdin while this thread drains stdout; writing everything first would
    deadlock once both pipe buffers fill.
    """
    try:
        proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except OSError as exc:
        raise DeobfError(f"cannot start {binary}: {exc}") from exc
    stdin, stdout, stderr_pipe = proc.stdin, proc.stdout, proc.stderr
    assert stdin is not None and stdout is not None and stderr_pipe is not None

    write_errors: list[OSError] = []

    def feed() -> None:
        try:
            for index, text in enumerate(texts):
                record = json.dumps({"id": index, "text": text}, ensure_ascii=False)
                stdin.write(record.encode("utf-8") + b"\n")
            stdin.close()
        except OSError as exc:
            write_errors.append(exc)

    writer = threading.Thread(target=feed, name="deobf-feed", daemon=True)
    writer.start()
    normalized: list[str] = []
    for line in stdout:
        record = json.loads(line)
        if record["id"] != len(normalized):
            proc.kill()
            raise DeobfError(f"deobf returned id {record['id']}, expected {len(normalized)}")
        normalized.append(record["text"])
    writer.join()
    stderr = stderr_pipe.read().decode("utf-8", errors="replace").strip()
    code = proc.wait()
    if code != 0 or write_errors:
        raise DeobfError(f"deobf exited with {code}: {stderr or write_errors}")
    if len(normalized) != len(texts):
        raise DeobfError(f"deobf returned {len(normalized)} records for {len(texts)} texts")
    return normalized
