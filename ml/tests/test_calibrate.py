"""Calibration on scores whose answer is known by construction."""

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from ruamel.yaml import YAML

from ml.data.pipeline import run_pipeline
from ml.eval.calibrate import CalibrationError, calibrate, lowest_threshold
from ml.eval.metrics import FloatArray
from ml.server.backends import LoadedModel
from ml.tests.synthetic import SMALL_DATASET, synthetic_lines, write_raw
from ml.train.baseline import LABELS, label_matrix

ROOT = Path(__file__).resolve().parents[2]

# Large enough for the dozen NORMAL rows of the synthetic val split to carry a budget.
TARGETS = {"rp_command": 0.3, "ooc": 0.25, "ic": 0.25, "escalation": 0.25}
OBSCENITY, INSULT, THREAT = (LABELS.index(name) for name in ("obscenity", "insult", "threat"))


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


def set_targets(policy: Path, targets: dict[str, float]) -> None:
    text = policy.read_text(encoding="utf-8")
    for name, value in targets.items():
        text, count = re.subn(rf"({name}: \{{ fpr: )[0-9.]+", rf"\g<1>{value}", text)
        assert count == 1, name
    policy.write_text(text, encoding="utf-8", newline="\n")


def scores_by_text(texts: Sequence[str], y: np.ndarray) -> dict[str, list[float]]:
    """NORMAL rows below insult-only rows, those below every other toxic row.

    Each label ranks the NORMAL rows with its own cyclic shift, so different labels have their
    highest scores on different messages.
    """
    normal = ~y.any(axis=1)
    insult_only = y[:, INSULT] & ~y[:, THREAT] & ~y[:, OBSCENITY]
    n = int(normal.sum())
    table: dict[str, list[float]] = {}
    normal_rank = insult_rank = 0
    for text, is_normal, is_insult_only in zip(texts, normal, insult_only, strict=True):
        if is_normal:
            table[text] = [0.05 + 0.4 * ((normal_rank + j * n // 3) % n) / n for j in range(len(LABELS))]
            normal_rank += 1
        elif is_insult_only:
            table[text] = [0.6 + 0.01 * insult_rank] * len(LABELS)
            insult_rank += 1
        else:
            table[text] = [0.9] * len(LABELS)
    return table


class Prepared:
    """Synthetic splits and a scorer that looks each text up in a table built from its labels."""

    def __init__(self, tmp_path: Path, deobf_binary: Path) -> None:
        raw = write_raw(tmp_path / "raw.txt", synthetic_lines(SMALL_DATASET))
        self.processed = tmp_path / "processed"
        self.manifest_path = tmp_path / "data_manifest.json"
        manifest = run_pipeline(raw, deobf_binary, self.processed, self.manifest_path, seed=1337)
        self.val_sha256: str = manifest["splits"]["val"]["sha256"]
        self.policy = tmp_path / "policy.yaml"
        shutil.copyfile(ROOT / "configs" / "policy.yaml", self.policy)
        set_targets(self.policy, TARGETS)
        self.report = tmp_path / "calibration.json"
        self.table: dict[str, list[float]] = {}
        for split in ("val", "test"):
            self.table.update(scores_by_text(*self.rows(split)))
        self.seen: list[str] = []

    def rows(self, split: str) -> tuple[list[str], np.ndarray]:
        table = pq.read_table(self.processed / f"{split}.parquet")
        return table.column("text_norm").to_pylist(), label_matrix(table)

    def scores(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        texts, y = self.rows(split)
        return np.array([self.table[text] for text in texts], dtype=np.float32), y

    def fired_share(self, split: str, thresholds: dict[str, float], rows: np.ndarray) -> float:
        """Share of `rows` on which any label of the channel reaches its threshold."""
        scores, _ = self.scores(split)
        fired = np.zeros(len(scores), dtype=bool)
        for label, value in thresholds.items():
            fired |= scores[:, LABELS.index(label)] >= np.float32(value)
        return float(fired[rows].mean())

    def score(self, texts: Sequence[str]) -> FloatArray:
        self.seen.extend(texts)
        return np.array([self.table[text] for text in texts], dtype=np.float64)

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
            report_path=self.report,
            load=self.load,
        )


def test_the_channel_fires_within_target_when_labels_hit_different_negatives(
    tmp_path: Path, deobf_binary: Path
) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    scores, y = prepared.scores("val")
    normal = ~y.any(axis=1)
    per_label = {
        label: lowest_threshold(scores[normal, LABELS.index(label)].astype(np.float64), TARGETS["ooc"])
        for label in LABELS
    }
    assert prepared.fired_share("val", per_label, normal) > TARGETS["ooc"]

    thresholds = prepared.calibrate()

    # Twelve NORMAL rows: three may fire, and one per label already uses all three.
    assert prepared.fired_share("val", thresholds["ooc"], normal) == 0.25
    assert prepared.fired_share("val", thresholds["escalation"], normal) == 0.25
    assert prepared.fired_share("val", thresholds["rp_command"], normal) <= TARGETS["rp_command"]


def test_insult_only_rows_are_negatives_of_ic(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    _, y = prepared.scores("val")
    normal = ~y.any(axis=1)
    insult_only = y[:, INSULT] & ~y[:, THREAT] & ~y[:, OBSCENITY]
    assert insult_only.sum() == 4

    thresholds = prepared.calibrate()

    assert set(thresholds["ic"]) == {"obscenity", "threat"}
    assert prepared.fired_share("val", thresholds["ic"], normal | insult_only) <= TARGETS["ic"]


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
    assert "rp_command: { fpr: 0.3 }" in after_text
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

    for key in ("limits", "window", "unknown_command_channel", "version"):
        assert after[key] == before[key]
    assert after["channels"]["rp_command"]["prefixes"] == before["channels"]["rp_command"]["prefixes"]


def test_the_report_measures_every_channel_on_val_and_test(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)

    thresholds = prepared.calibrate()

    report = json.loads(prepared.report.read_text(encoding="utf-8"))
    assert report["model_id"] == "rubert_tiny2-fixture"
    assert report["thresholds_source"] == "val"
    assert report["data"]["val_sha256"] == prepared.val_sha256
    assert set(report["channels"]) == {"rp_command", "ooc", "ic", "escalation"}
    # One of the sixteen rows of ic may not fire without a second label following it.
    assert report["channels"]["ic"]["f"] == 4 / 16
    assert report["channels"]["ooc"]["f"] == 1 / 12
    for name, channel in report["channels"].items():
        assert channel["target"] == TARGETS[name]
        assert channel["thresholds"] == thresholds[name]
        for split in ("val", "test"):
            _, y = prepared.scores(split)
            normal = ~y.any(axis=1)
            insult_only = y[:, INSULT] & ~y[:, THREAT] & ~y[:, OBSCENITY]
            subsets = {
                "negatives": normal | insult_only if name == "ic" else normal,
                "normal": normal,
                "insult_only": insult_only,
                "toxic": y.any(axis=1),
                "threat_or_obscenity": y[:, THREAT] | y[:, OBSCENITY],
            }
            assert set(channel[split]) == set(subsets)
            for subset, rows in subsets.items():
                expected = prepared.fired_share(split, thresholds[name], rows)
                assert channel[split][subset] == {"share": expected, "n": int(rows.sum())}, (
                    name,
                    split,
                    subset,
                )


def test_test_scores_do_not_move_the_thresholds(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    first = prepared.calibrate()
    first_report = json.loads(prepared.report.read_text(encoding="utf-8"))
    test_texts, _ = prepared.rows("test")
    for text in test_texts:
        prepared.table[text] = [0.999] * len(LABELS)

    second = prepared.calibrate()

    second_report = json.loads(prepared.report.read_text(encoding="utf-8"))
    assert second == first
    assert second_report["channels"]["ooc"]["test"]["normal"]["share"] == 1.0
    assert first_report["channels"]["ooc"]["test"]["normal"]["share"] < 1.0


def test_calibrate_refuses_rp_command_laxer_than_ooc(tmp_path: Path, deobf_binary: Path) -> None:
    prepared = Prepared(tmp_path, deobf_binary)
    set_targets(prepared.policy, {"rp_command": 0.1, "ooc": 0.5})
    swapped = prepared.policy.read_text(encoding="utf-8")

    with pytest.raises(CalibrationError, match="rp_command"):
        prepared.calibrate()
    assert prepared.policy.read_text(encoding="utf-8") == swapped
    assert not prepared.report.exists()
