"""The data manifest `ml/data/manifest.json`: the record every consumer checks its splits against."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_MANIFEST = Path("ml/data/manifest.json")
DEFAULT_PROCESSED = Path("var/data/processed")


class ManifestMismatchError(ValueError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        manifest: dict[str, Any] = json.load(fh)
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def split_sha256(manifest: dict[str, Any], name: str) -> str:
    sha: str = manifest["splits"][name]["sha256"]
    return sha


def load_split(processed_dir: Path, name: str, manifest_path: Path) -> pa.Table:
    """Reads one split after checking its file sha256 against the manifest."""
    path = processed_dir / f"{name}.parquet"
    expected = split_sha256(read_manifest(manifest_path), name)
    actual = file_sha256(path)
    if actual != expected:
        raise ManifestMismatchError(
            f"split {name}: {path} has sha256 {actual}, manifest {manifest_path} expects {expected}; "
            "rerun `make data`"
        )
    return pq.read_table(path)
