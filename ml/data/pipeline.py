"""`make data`: raw OK.ru file -> normalized, deduplicated, stratified parquet splits and the manifest."""

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ml.data.dedup import Example, dedup, text_sha256
from ml.data.manifest import ManifestMismatchError, file_sha256, read_manifest, write_manifest
from ml.data.normalize import deobf_version, normalize_texts
from ml.data.parse import NORMAL, TOXIC_LABELS, parse_dataset
from ml.data.split import FRACTIONS, MIN_STRATUM, SPLIT_NAMES, combination, stratified_split
from ml.runinfo import git_commit, git_dirty, utc_now

log = logging.getLogger(__name__)

SPLIT_SCHEMA = pa.schema(
    [
        ("line_no", pa.int64()),
        ("labels", pa.string()),
        ("obscenity", pa.bool_()),
        ("insult", pa.bool_()),
        ("threat", pa.bool_()),
        ("text_raw", pa.string()),
        ("text_norm", pa.string()),
        ("text_sha256", pa.string()),
    ]
)


def run_pipeline(
    raw_path: Path, deobf_binary: Path, out_dir: Path, manifest_path: Path, seed: int
) -> dict[str, Any]:
    """Builds the splits and writes the manifest; returns the manifest as written.

    The raw sha256 is recorded on the first run and enforced on every later run against the same
    manifest, so a silently replaced dataset fails instead of producing new splits.
    """
    raw_sha = file_sha256(raw_path)
    previous = read_manifest(manifest_path) if manifest_path.is_file() else None
    if previous is not None and previous["raw_sha256"] != raw_sha:
        raise ManifestMismatchError(
            f"raw file {raw_path} has sha256 {raw_sha}, manifest {manifest_path} "
            f"records {previous['raw_sha256']}"
        )

    version = deobf_version(deobf_binary)
    with raw_path.open(encoding="utf-8", newline="") as fh:
        records = parse_dataset(fh)
    log.info("parsed %d records from %s", len(records), raw_path)

    normalized = normalize_texts(deobf_binary, [record.text for record in records])
    examples = [
        Example(
            line_no=record.line_no,
            labels=record.labels,
            text_raw=record.text,
            text_norm=text_norm,
            text_sha256=text_sha256(text_norm),
        )
        for record, text_norm in zip(records, normalized, strict=True)
    ]
    kept, stats = dedup(examples)
    log.info(
        "dedup: %d duplicates removed, %d conflict groups (%d rows) removed, %d rows left",
        stats.duplicates_removed,
        stats.conflict_groups,
        stats.conflict_rows_removed,
        stats.output_rows,
    )

    splits = stratified_split(kept, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_entries: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        path = out_dir / f"{name}.parquet"
        write_split(path, splits[name])
        split_entries[name] = {
            "file": path.name,
            "sha256": file_sha256(path),
            "rows": len(splits[name]),
            "labels": label_counts(splits[name]),
            "combinations": dict(sorted(Counter(combination(r.labels) for r in splits[name]).items())),
        }

    if previous is not None and previous.get("splits") != split_entries:
        log.warning("splits differ from the previous manifest %s; it is overwritten", manifest_path)

    manifest: dict[str, Any] = {
        "raw_path": raw_path.as_posix(),
        "raw_sha256": raw_sha,
        "normalizer_version": version,
        "seed": seed,
        "split_fractions": dict(zip(SPLIT_NAMES, FRACTIONS, strict=True)),
        "min_stratum": MIN_STRATUM,
        "dedup": {
            "input_rows": stats.input_rows,
            "duplicates_removed": stats.duplicates_removed,
            "conflict_groups": stats.conflict_groups,
            "conflict_rows_removed": stats.conflict_rows_removed,
            "output_rows": stats.output_rows,
        },
        "splits": split_entries,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "generated_at": utc_now(),
    }
    write_manifest(manifest_path, manifest)
    return manifest


def label_counts(rows: Sequence[Example]) -> dict[str, int]:
    counts = Counter(label for row in rows for label in row.labels)
    return {label: counts[label] for label in (NORMAL, *TOXIC_LABELS)}


def write_split(path: Path, rows: Sequence[Example]) -> None:
    """Writes with pyarrow directly: no pandas metadata, so equal rows give byte-equal files."""
    table = pa.table(
        {
            "line_no": [r.line_no for r in rows],
            "labels": [",".join(r.labels) for r in rows],
            "obscenity": ["OBSCENITY" in r.labels for r in rows],
            "insult": ["INSULT" in r.labels for r in rows],
            "threat": ["THREAT" in r.labels for r in rows],
            "text_raw": [r.text_raw for r in rows],
            "text_norm": [r.text_norm for r in rows],
            "text_sha256": [r.text_sha256 for r in rows],
        },
        schema=SPLIT_SCHEMA,
    )
    pq.write_table(table, path, compression="zstd")
