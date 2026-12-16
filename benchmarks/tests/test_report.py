import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from benchmarks.report import RefusalError, ensure_clean, read_policy, write_report

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 64

REPORT: dict[str, Any] = {
    "schema_version": 1,
    "generated_at": "2026-12-16T12:00:00Z",
    "git_commit": "0123456789abcdef0123456789abcdef01234567",
    "git_dirty": False,
    "environment": {
        "os": "Windows 10",
        "cpu": "cpu",
        "cpu_cores": 4,
        "ram_gb": 16.0,
        "go_version": "go1.27.1",
        "python_version": "3.12.1",
        "inference_backend": "onnx",
        "in_docker": False,
    },
    "dataset": {
        "source": "OK.ru Toxic Comments, test split",
        "test_split_sha256": SHA,
        "adversarial_manifest_sha256": SHA,
        "seed": 1337,
        "n_toxic": 800,
        "n_normal": 800,
    },
    "models": [{"model_id": "m", "family": "rubert_tiny2", "normalizer_version": "deobf/1"}],
    "policy": {"policy_version": "1:abc", "calibration_source": "val:x", "profile": "ooc"},
}


def test_a_valid_report_is_written_under_its_date_and_commit(tmp_path: Path) -> None:
    path = write_report(REPORT, tmp_path)
    assert path.name == "report-20261216-0123456.json"
    assert json.loads(path.read_text(encoding="utf-8")) == REPORT


@pytest.mark.parametrize(
    "key, value",
    [("schema_version", 2), ("policy", {"policy_version": "1", "calibration_source": "uncalibrated"})],
)
def test_a_report_that_breaks_the_schema_is_not_written(tmp_path: Path, key: str, value: object) -> None:
    report = copy.deepcopy(REPORT) | {key: value}
    with pytest.raises(jsonschema.ValidationError):
        write_report(report, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_the_policy_profile_is_ooc_with_its_calibrated_thresholds() -> None:
    policy = read_policy(ROOT / "configs" / "policy.yaml")
    assert set(policy.thresholds) == {"obscenity", "insult", "threat"}
    assert policy.calibration_source.startswith("val:")
    assert policy.calibration_model_id.startswith("rubert_tiny2-")
    assert policy.version.startswith("1:")


def test_an_uncalibrated_policy_is_refused(tmp_path: Path) -> None:
    text = (ROOT / "configs" / "policy.yaml").read_text(encoding="utf-8")
    start = text.index("source: val:")
    end = text.index("\n", start)
    path = tmp_path / "policy.yaml"
    path.write_text(text[:start] + "source: uncalibrated" + text[end:], encoding="utf-8")
    with pytest.raises(RefusalError, match="uncalibrated"):
        read_policy(path)


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=none"]
    subprocess.run(["git", *identity, *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "--quiet", "-m", "init")
    return tmp_path


@pytest.mark.parametrize("path", ["code.py", "untracked.py"])
def test_a_dirty_tree_is_refused(repo: Path, path: str) -> None:
    (repo / path).write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RefusalError, match="uncommitted"):
        ensure_clean(repo)


def test_results_and_plots_of_earlier_runs_do_not_make_the_tree_dirty(repo: Path) -> None:
    for name in ("benchmarks/results/report.json", "docs/img/plot.png"):
        target = repo / name
        target.parent.mkdir(parents=True)
        target.write_text("x", encoding="utf-8")
    ensure_clean(repo)
