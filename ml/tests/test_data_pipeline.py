import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ml.data.dedup import text_sha256
from ml.data.manifest import ManifestMismatchError, file_sha256, load_split
from ml.data.normalize import DeobfError, deobf_version, normalize_texts
from ml.data.pipeline import run_pipeline
from ml.data.split import SPLIT_NAMES
from ml.tests.synthetic import SMALL_DATASET, synthetic_lines, write_raw

DUPLICATE = "__label__NORMAL Тихий дом утром погода"
CONFLICT = [
    "__label__NORMAL спорная фраза про соседа",
    "__label__INSULT Спорная фраза про соседа",
]


def raw_lines() -> list[str]:
    return [*synthetic_lines(SMALL_DATASET), DUPLICATE, *CONFLICT]


def run_into(tmp: Path, deobf: Path, raw: Path, manifest: Path | None = None) -> dict[str, object]:
    return run_pipeline(
        raw_path=raw,
        deobf_binary=deobf,
        out_dir=tmp / "processed",
        manifest_path=manifest or tmp / "manifest.json",
        seed=1337,
    )


def test_deobf_version_matches_go_constant(deobf_binary: Path) -> None:
    assert deobf_version(deobf_binary) == "deobf/1"


def test_normalize_texts_streams_through_binary_in_order(deobf_binary: Path) -> None:
    texts = ["ПРИВЕТ", "пpивeт", "ты x.y.й", "", *[f"строка {i}" for i in range(3000)]]
    normalized = normalize_texts(deobf_binary, texts)
    assert normalized[:4] == ["привет", "привет", "ты хуй", ""]
    assert normalized[4:] == [f"строка {i}" for i in range(3000)]


def test_normalize_texts_reports_binary_failure(tmp_path: Path) -> None:
    with pytest.raises(DeobfError):
        normalize_texts(tmp_path / "missing-deobf", ["текст"])


def test_pipeline_writes_splits_and_manifest(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    manifest = run_into(tmp_path, deobf_binary, raw)

    assert manifest["raw_sha256"] == file_sha256(raw)
    assert manifest["normalizer_version"] == "deobf/1"
    assert manifest["seed"] == 1337
    assert len(str(manifest["git_commit"])) == 40
    dedup = manifest["dedup"]
    assert isinstance(dedup, dict)
    assert dedup["input_rows"] == len(raw_lines())
    assert dedup["duplicates_removed"] == 1
    assert dedup["conflict_groups"] == 1
    assert dedup["conflict_rows_removed"] == 2

    splits = manifest["splits"]
    assert isinstance(splits, dict)
    assert set(splits) == set(SPLIT_NAMES)
    total = 0
    for name in SPLIT_NAMES:
        path = tmp_path / "processed" / f"{name}.parquet"
        assert splits[name]["sha256"] == file_sha256(path)
        table = pq.read_table(path)
        assert splits[name]["rows"] == table.num_rows
        assert set(splits[name]["labels"]) == {"NORMAL", "OBSCENITY", "INSULT", "THREAT"}
        total += table.num_rows
    assert total == dedup["output_rows"]
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_parquet_keeps_raw_and_normalized_text(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    run_into(tmp_path, deobf_binary, raw)
    rows = []
    for name in SPLIT_NAMES:
        rows += pq.read_table(tmp_path / "processed" / f"{name}.parquet").to_pylist()
    kept_duplicate = [r for r in rows if r["text_norm"] == "тихий дом утром погода"]
    assert len(kept_duplicate) == 1
    assert kept_duplicate[0]["text_raw"] == "тихий дом утром погода"
    assert all(r["text_sha256"] == text_sha256(r["text_norm"]) for r in rows)
    assert not any("спорная" in r["text_norm"] for r in rows)
    threat = next(r for r in rows if r["labels"] == "INSULT,THREAT")
    assert (threat["obscenity"], threat["insult"], threat["threat"]) == (False, True, True)


def test_splits_have_disjoint_normalized_hashes(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    run_into(tmp_path, deobf_binary, raw)
    hashes = {
        name: set(pq.read_table(tmp_path / "processed" / f"{name}.parquet").column("text_sha256").to_pylist())
        for name in SPLIT_NAMES
    }
    assert hashes["train"].isdisjoint(hashes["val"])
    assert hashes["train"].isdisjoint(hashes["test"])
    assert hashes["val"].isdisjoint(hashes["test"])


def test_two_runs_produce_identical_split_hashes(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    first = run_into(tmp_path / "a", deobf_binary, raw)
    second = run_into(tmp_path / "b", deobf_binary, raw)
    assert first["splits"] == second["splits"]


def test_rerun_verifies_raw_sha_against_manifest(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    manifest_path = tmp_path / "manifest.json"
    run_into(tmp_path, deobf_binary, raw, manifest_path)
    run_into(tmp_path, deobf_binary, raw, manifest_path)

    write_raw(raw, [*raw_lines(), "__label__NORMAL новая строка"])
    with pytest.raises(ManifestMismatchError, match="raw"):
        run_into(tmp_path, deobf_binary, raw, manifest_path)


def test_load_split_verifies_sha(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", raw_lines())
    run_into(tmp_path, deobf_binary, raw)
    processed = tmp_path / "processed"
    table = load_split(processed, "val", tmp_path / "manifest.json")
    assert table.num_rows > 0

    (processed / "val.parquet").write_bytes(b"corrupted")
    with pytest.raises(ManifestMismatchError, match="val"):
        load_split(processed, "val", tmp_path / "manifest.json")
