import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml.data.manifest import file_sha256
from ml.tests.conftest import deobf_binary

__all__ = ["deobf_binary"]

TOXIC_COMBINATIONS = ("INSULT", "THREAT", "OBSCENITY", "INSULT+THREAT")
WORDS = ("сегодня", "человек", "правило", "машина", "погода", "быстро", "сказал", "оружие", "дорога", "ты")


def write_test_split(directory: Path, n_toxic: int = 120, n_normal: int = 120) -> tuple[Path, Path]:
    """A test.parquet shaped like the real one and the data manifest that pins its sha256."""
    rows = []
    for i in range(n_toxic + n_normal):
        labels = TOXIC_COMBINATIONS[i % len(TOXIC_COMBINATIONS)] if i < n_toxic else "NORMAL"
        text = f"{WORDS[i % 10]} {WORDS[(i // 3) % 10]}, {WORDS[(i // 7) % 10]} номер {i}"
        rows.append(
            {
                "line_no": i + 1,
                "labels": labels,
                "obscenity": "OBSCENITY" in labels,
                "insult": "INSULT" in labels,
                "threat": "THREAT" in labels,
                "text_raw": text,
                "text_norm": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    processed = directory / "processed"
    processed.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), processed / "test.parquet")
    manifest = directory / "manifest.json"
    manifest.write_text(
        json.dumps({"splits": {"test": {"sha256": file_sha256(processed / "test.parquet")}}}),
        encoding="utf-8",
    )
    return processed, manifest


@pytest.fixture
def split(tmp_path: Path) -> tuple[Path, Path]:
    return write_test_split(tmp_path)
