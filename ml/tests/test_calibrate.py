"""Calibration on scores whose answer is known by construction."""

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ruamel.yaml import YAML

from ml.data.pipeline import run_pipeline
from ml.eval.calibrate import CalibrationError, calibrate, lowest_threshold
from ml.eval.metrics import FloatArray
from ml.server.backends import LoadedModel
from ml.tests.synthetic import SMALL_DATASET, synthetic_lines, write_raw

ROOT = Path(__file__).resolve().parents[2]


def float32_above(value: float) -> float:
    return float(np.nextafter(np.float32(value), np.float32(np.inf)))


def test_lowest_threshold_admits_exactly_the_budget() -> None:
    negatives = np.arange(1, 101, dtype=np.float64) / 128  # exact in float32
    threshold = lowest_threshold(negatives, 0.05)
    assert threshold == float32_above(95 / 128)
    assert np.mean(negatives >= threshold) == 0.05
    assert np.mean(negatives >= float(np.nextafter(np.float32(threshold), np.float32(0)))) > 0.05


def test_lowest_threshold_rejects_tied_negatives_together() -> None:
    negatives = np.array([0.1] * 90 + [0.5] * 10)
    threshold = lowest_threshold(negatives, 0.05)
    assert threshold == float32_above(0.5)
    assert np.mean(negatives.astype(np.float32) >= np.float32(threshold)) == 0.0


def test_lowest_threshold_is_exact_for_the_float32_scores_the_service_sees() -> None:
    negatives = np.random.default_rng(0).uniform(size=20_364)
    threshold = np.float32(lowest_threshold(negatives, 0.01))
    served = negatives.astype(np.float32)
    assert np.mean(served >= threshold) <= 0.01
    assert np.mean(served >= np.nextafter(threshold, np.float32(0))) > 0.01


@pytest.mark.parametrize("negatives", [np.ones(100), np.zeros(100)], ids=["all ones", "all zeros"])
def test_threshold_outside_the_open_unit_interval_is_an_error(negatives: FloatArray) -> None:
    fpr = 0.05 if negatives[0] == 1 else 1.0
    with pytest.raises(CalibrationError):
        lowest_threshold(negatives, fpr)


class Prepared:
    """Synthetic splits plus a scorer that ranks NORMAL val texts 0..n-1 into (0, 0.9)."""

    def __init__(self, tmp_path: Path, deobf_binary: Path) -> None:
        raw = write_raw(tmp_path / "raw.txt", synthetic_lines(SMALL_DATASET))
        self.processed = tmp_path / "processed"
        self.manifest_path = tmp_path / "data_manifest.json"
        manifest = run_pipeline(raw, deobf_binary, self.processed, self.manifest_path, seed=1337)
        self.val_sha256: str = manifest["splits"]["val"]["sha256"]
        self.policy = tmp_path / "policy.yaml"
        shutil.copyfile(ROOT / "configs" / "policy.yaml", self.policy)
        self.seen: list[str] = []

    def score(self, texts: Sequence[str]) -> FloatArray:
        self.seen.extend(texts)
        column = np.arange(len(texts), dtype=np.float64) / len(texts) * 0.9 + 0.05
        return np.column_stack([column, column, column])

    def load(self, _: Path) -> LoadedModel:
        return LoadedModel(
            model_id="rubert_tiny2-fixture",
            family="rubert_tiny2",
            normalizer_version="deobf/1",
            train_data_sha256="0" * 64,
            backend="onnx",
            score=self.score,
        )

    def calibrate(self) -> dict[str, dict[str, float]]:
        return calibrate(
            model_dir=Path("unused"),
            processed_dir=self.processed,
            data_manifest_path=self.manifest_path,
            policy_path=self.policy,
            load=self.load,
        )


def read_yaml(path: Path) -> Any:
    return YAML(typ="safe").load(path.read_text(encoding="utf-8"))


def test_calibrate_writes_thresholds_and_keeps_comments(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    before_text = prepared.policy.read_text(encoding="utf-8")
    before = read_yaml(prepared.policy)

    thresholds = prepared.calibrate()

    after_text = prepared.policy.read_text(encoding="utf-8")
    after = read_yaml(prepared.policy)
    comments = [line.strip() for line in before_text.splitlines() if line.strip().startswith("#")]
    assert comments
    for comment in comments:
        assert comment in after_text
    # Lines calibration has no business with stay byte for byte, spaces inside braces included.
    assert "rp_command: { fpr: 0.05 }" in after_text
    assert "thresholds: { obscenity: " in after_text

    assert after["calibration"]["source"] == f"val:{prepared.val_sha256}"
    assert after["calibration"]["val_split_sha256"] == prepared.val_sha256
    assert after["calibration"]["model_id"] == "rubert_tiny2-fixture"
    assert after["calibration"]["targets"] == before["calibration"]["targets"]

    sections = {
        "rp_command": after["channels"]["rp_command"],
        "ooc": after["channels"]["ooc"],
        "ic": after["channels"]["ic"],
        "escalation": after["escalation"],
    }
    assert set(sections["ic"]["thresholds"]) == {"obscenity", "threat"}
    for name, section in sections.items():
        assert section["thresholds"] == thresholds[name]

    # The scorer is called once, with the NORMAL rows of val and nothing else.
    n = len(prepared.seen)
    assert n > 0
    scores = prepared.score(prepared.seen[:n])
    for name, values in thresholds.items():
        target = before["calibration"]["targets"][name]["fpr"]
        for value in values.values():
            assert np.mean(scores[:, 0].astype(np.float32) >= np.float32(value)) <= target

    for key in ("limits", "window", "unknown_command_channel", "version"):
        assert after[key] == before[key]
    assert after["channels"]["rp_command"]["prefixes"] == before["channels"]["rp_command"]["prefixes"]


def test_calibrate_refuses_rp_command_laxer_than_ooc(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    text = prepared.policy.read_text(encoding="utf-8")
    swapped = text.replace("rp_command: { fpr: 0.05 }", "rp_command: { fpr: 0.001 }").replace(
        "ooc: { fpr: 0.01 }", "ooc: { fpr: 0.5 }"
    )
    assert swapped != text
    prepared.policy.write_text(swapped, encoding="utf-8", newline="\n")

    with pytest.raises(CalibrationError, match="rp_command"):
        prepared.calibrate()
    assert prepared.policy.read_text(encoding="utf-8") == swapped
