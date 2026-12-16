"""The report file: refusals, parts written by the two bench targets, assembly and schema check.

bench-quality and bench-load each save their sections under var/bench/parts/<commit>. The report of a
commit is assembled from whatever parts exist for it and is never edited by hand.
"""

import hashlib
import json
import logging
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from benchmarks.adversarial.generate import manifest_sha256
from ml.data.manifest import read_manifest, split_sha256
from ml.eval.baseline_report import parameter_count
from ml.runinfo import git_commit, hardware, utc_now
from ml.train.baseline import MANIFEST_FILE

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "benchmarks" / "schema" / "report.schema.json"
RESULTS = ROOT / "benchmarks" / "results"
PARTS = ROOT / "var" / "bench" / "parts"
# What the bench targets write themselves; every other change makes a run unreproducible.
GENERATED = ("benchmarks/results/", "docs/img/")
PROFILE = "ooc"
POLICY_PATH = Path("configs/policy.yaml")
SOURCE = "OK.ru Toxic Comments, test split"


class RefusalError(RuntimeError):
    """The run would produce numbers that must not be published."""


@dataclass(frozen=True)
class Policy:
    version: str  # as the service reports it: format version and 12 hex digits of the file's sha256
    calibration_source: str
    calibration_model_id: str
    thresholds: Mapping[str, float]  # of the PROFILE channel


def read_policy(path: Path) -> Policy:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    calibration = config["calibration"]
    source = str(calibration.get("source") or "")
    if source in ("", "uncalibrated"):
        raise RefusalError(f"{path}: thresholds are uncalibrated; run `make calibrate` first")
    return Policy(
        version=f"{config['version']}:{hashlib.sha256(raw).hexdigest()[:12]}",
        calibration_source=source,
        calibration_model_id=str(calibration["model_id"]),
        thresholds={label: float(v) for label, v in config["channels"][PROFILE]["thresholds"].items()},
    )


def ensure_clean(root: Path = ROOT) -> None:
    status = subprocess.run(
        ["git", "-c", "core.quotepath=false", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    dirty = [line[3:] for line in status.stdout.splitlines() if not line[3:].startswith(GENERATED)]
    if dirty:
        raise RefusalError(f"uncommitted changes, commit them before a benchmark run: {dirty[:10]}")


def environment() -> dict[str, Any]:
    go = subprocess.run(["go", "env", "GOVERSION"], cwd=ROOT, capture_output=True, text=True, check=True)
    return hardware() | {
        "gpu": None,  # both servers score on the CPU
        "go_version": go.stdout.strip(),
        "inference_backend": "onnx",
        "in_docker": False,
    }


def dataset_section(golden: Path, data_manifest: Path) -> dict[str, Any]:
    manifest = json.loads(golden.read_text(encoding="utf-8"))
    return {
        "source": SOURCE,
        "test_split_sha256": split_sha256(read_manifest(data_manifest), "test"),
        "adversarial_manifest_sha256": manifest_sha256(golden),
        "seed": manifest["seed"],
        "n_toxic": manifest["n_toxic"],
        "n_normal": manifest["n_normal"],
    }


def policy_section(policy: Policy) -> dict[str, Any]:
    return {
        "policy_version": policy.version,
        "calibration_source": policy.calibration_source,
        "profile": PROFILE,
    }


def model_section(model_dir: Path) -> dict[str, Any]:
    manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    return {
        "model_id": manifest["model_id"],
        "family": manifest["family"],
        "normalizer_version": manifest["normalizer_version"],
        "params": parameter_count(manifest),
    }


def write_report(report: Mapping[str, Any], results_dir: Path, name: str | None = None) -> Path:
    """Validates against the schema, then writes. Raises jsonschema.ValidationError and writes nothing."""
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(report)
    date = str(report["generated_at"])[:10].replace("-", "")
    path = results_dir / (name or f"report-{date}-{str(report['git_commit'])[:7]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    log.info("report written to %s", path)
    return path


def publish(
    part: str,
    sections: Mapping[str, Any],
    parts_dir: Path = PARTS,
    results_dir: Path = RESULTS,
) -> Path:
    """Saves one target's sections and rewrites the report of this commit from all saved parts.

    sections holds report keys; "models" lists are merged by model_id.
    """
    commit = git_commit()
    directory = parts_dir / commit
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{part}.json").write_text(json.dumps(sections, ensure_ascii=False), encoding="utf-8")

    merged: dict[str, Any] = {}
    models: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for model in saved.pop("models"):
            models[model["model_id"]] = models.get(model["model_id"], {}) | model
        for key in ("environment", "dataset", "policy"):
            if merged.get(key, saved[key]) != saved[key]:
                raise RefusalError(f"{path}: {key} differs from the other part of this commit")
        merged |= saved
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "git_commit": commit,
        "git_dirty": False,
        **merged,
        "models": [models[key] for key in sorted(models)],
    }
    existing = sorted(results_dir.glob(f"report-*-{commit[:7]}.json"))
    return write_report(report, results_dir, existing[0].name if existing else None)
