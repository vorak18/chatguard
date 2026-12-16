"""Draws the sample from the test split, writes its variants and pins them in the golden manifest."""

import hashlib
import json
import logging
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from benchmarks.adversarial.perturb import FAMILIES, eligible, perturb
from ml.data.manifest import file_sha256, load_split

log = logging.getLogger(__name__)

SEED = 1337
N_TOXIC = 800
N_NORMAL = 800
# limits.max_text_bytes of the service: longer messages are refused before the model sees them.
MAX_TEXT_BYTES = 1024
NORMAL = "NORMAL"
CLEAN = "clean"
DEFAULT_OUT = Path("var/bench")
DEFAULT_GOLDEN = Path("benchmarks/golden/adversarial.manifest.json")


class GoldenMismatchError(ValueError):
    pass


def variant(text: str, sha: str, family: str, seed: int) -> random.Random:
    """One stream per message and family, so a change to one family leaves the others' files alone."""
    return random.Random(f"{seed}:{family}:{sha}")


def manifest_sha256(path: Path) -> str:
    """Sha256 of the manifest with LF endings, whatever the checkout wrote."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation by largest remainder; ties go to the earlier name."""
    population = sum(sizes.values())
    quotas = {name: size * total // population for name, size in sizes.items()}
    remainders = sorted(sizes, key=lambda name: (-(sizes[name] * total % population), name))
    for name in remainders[: total - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def _sample(rows: list[dict[str, str]], n_toxic: int, n_normal: int, seed: int) -> list[dict[str, str]]:
    by_labels: dict[str, list[dict[str, str]]] = {}
    for row in sorted(rows, key=lambda row: row["id"]):
        by_labels.setdefault(row["labels"], []).append(row)
    normal = by_labels.pop(NORMAL, [])
    n_eligible_toxic = sum(map(len, by_labels.values()))
    if n_eligible_toxic < n_toxic or len(normal) < n_normal:
        raise ValueError(
            f"test split has {n_eligible_toxic} eligible toxic and {len(normal)} eligible NORMAL messages, "
            f"need {n_toxic} and {n_normal}"
        )
    rng = random.Random(f"{seed}:sample")
    quotas = _quotas({name: len(group) for name, group in by_labels.items()}, n_toxic)
    toxic = [row for name in sorted(by_labels) for row in rng.sample(by_labels[name], quotas[name])]
    picked = rng.sample(normal, n_normal)
    return sorted(toxic, key=lambda row: row["id"]) + sorted(picked, key=lambda row: row["id"])


def write_jsonl(path: Path, records: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def generate(
    processed_dir: Path,
    data_manifest_path: Path,
    out_dir: Path = DEFAULT_OUT,
    golden_path: Path = DEFAULT_GOLDEN,
    *,
    n_toxic: int = N_TOXIC,
    n_normal: int = N_NORMAL,
    seed: int = SEED,
) -> dict[str, Any]:
    """Writes clean.jsonl and one file per family to out_dir and returns their manifest.

    The first call writes golden_path. Later calls must reproduce it: on any difference they raise
    GoldenMismatchError and leave it untouched.
    """
    table = load_split(processed_dir, "test", data_manifest_path)
    columns = zip(
        table.column("text_sha256").to_pylist(),
        table.column("text_raw").to_pylist(),
        table.column("labels").to_pylist(),
        strict=True,
    )
    rows = [{"id": sha, "text": text, "labels": labels} for sha, text, labels in columns]
    usable = [
        row
        for row in rows
        if len(row["text"].encode()) <= MAX_TEXT_BYTES and all(eligible(row["text"], f) for f in FAMILIES)
    ]
    sample = _sample(usable, n_toxic, n_normal, seed)

    write_jsonl(out_dir / f"{CLEAN}.jsonl", sample)
    for family in FAMILIES:
        write_jsonl(
            out_dir / f"{family}.jsonl",
            (
                row
                | {"text": perturb(row["text"], family, variant(row["text"], row["id"], family, seed)).text}
                for row in sample
            ),
        )

    by_labels: dict[str, int] = {}
    for row in sample:
        by_labels[row["labels"]] = by_labels.get(row["labels"], 0) + 1
    manifest: dict[str, Any] = {
        "version": 1,
        "seed": seed,
        "test_split_sha256": file_sha256(processed_dir / "test.parquet"),
        "n_toxic": n_toxic,
        "n_normal": n_normal,
        "max_text_bytes": MAX_TEXT_BYTES,
        "test_rows": len(rows),
        "excluded_ineligible": len(rows) - len(usable),
        "sample_labels": by_labels,
        "families": {family: len(sample) for family in FAMILIES},
        "files": {f"{name}.jsonl": file_sha256(out_dir / f"{name}.jsonl") for name in (CLEAN, *FAMILIES)},
    }
    if golden_path.exists():
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        if golden != manifest:
            differing = sorted(
                key for key in golden.keys() | manifest.keys() if golden.get(key) != manifest.get(key)
            )
            raise GoldenMismatchError(
                f"generated set differs from {golden_path} in {differing}; the manifest is frozen"
            )
        log.info("generated set matches %s", golden_path)
    else:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        golden_path.write_text(text, encoding="utf-8", newline="\n")
        log.info("wrote %s; commit it", golden_path)
    return manifest
