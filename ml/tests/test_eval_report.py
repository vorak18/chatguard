"""Near-duplicate filtering and the two definitions of Recall@FPR in the final report."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ml.data.pipeline import run_pipeline
from ml.eval.baseline_report import near_dup_mask, write_report
from ml.eval.metrics import recall_at_fpr_vs_all, recall_at_fpr_vs_normal
from ml.tests.synthetic import SMOKE_DATASET, synthetic_lines, write_raw
from ml.train.baseline import BaselineConfig, train_baseline


def test_near_duplicates_ignore_spaces_punctuation_and_underscores() -> None:
    train = ["ты кто такой", "привет_мир!"]
    test = ["ты, кто такой?!", "тыктотакой", "привет мир", "ты кто такая", "Ты кто такой"]
    assert near_dup_mask(test, train).tolist() == [True, True, True, False, False]


def test_all_negatives_include_rows_toxic_for_another_label() -> None:
    # Column 0 is the label under test; rows 2 and 3 are toxic only for column 1 and score high on 0.
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 0], [0, 0]], dtype=bool)
    scores = np.array([[0.9, 0], [0.6, 0], [0.8, 1], [0.7, 1], [0.2, 0], [0.1, 0]])
    normal = ~y.any(axis=1)

    vs_normal = recall_at_fpr_vs_normal(y, scores, normal, 0, 0.0)
    vs_all = recall_at_fpr_vs_all(y, scores, 0, 0.0)

    assert (vs_normal.recall, vs_normal.n_neg) == (1.0, 2)
    assert (vs_all.recall, vs_all.n_neg) == (0.5, 4)


def test_report_has_both_negative_sets_and_a_deduplicated_block(tmp_path: Path, deobf_binary: Path) -> None:
    # Every fourth line gets a twin that differs by punctuation only, so some pairs straddle the
    # split while most test rows, and every label, survive the filter.
    base = synthetic_lines([(labels, 3 * count) for labels, count in SMOKE_DATASET])
    lines = [*base, *(line + " !!!" for line in base[::4])]
    raw = write_raw(tmp_path / "raw.txt", lines)
    processed = tmp_path / "processed"
    manifest_path = tmp_path / "data_manifest.json"
    data_manifest = run_pipeline(raw, deobf_binary, processed, manifest_path, seed=1337)
    model_dir = train_baseline(
        processed, manifest_path, tmp_path / "models", tmp_path / "runs", BaselineConfig(c_grid=(1.0,))
    )

    report = write_report(model_dir, processed, manifest_path, tmp_path / "report.json", n_resamples=20)

    train_texts = pq.read_table(processed / "train.parquet").column("text_norm").to_pylist()
    test_texts = pq.read_table(processed / "test.parquet").column("text_norm").to_pylist()
    expected = int(near_dup_mask(test_texts, train_texts).sum())
    assert expected > 0

    dedup = report["metrics_test_dedup"]
    total = data_manifest["splits"]["test"]["rows"]
    assert dedup["near_dup_rows"] == expected
    assert dedup["rows"] == total - expected
    assert dedup["pr_auc"]["macro"]["n"] == total - expected
    assert report["metrics"]["pr_auc"]["macro"]["n"] == total
    for block in (report["metrics"], dedup):
        assert set(block) >= {"pr_auc", "macro_f1", "recall_at_fpr", "recall_at_fpr_all_negatives"}
        for target in ("0.01", "0.05"):
            vs_normal = block["recall_at_fpr"][target]["threat"]
            vs_all = block["recall_at_fpr_all_negatives"][target]["threat"]
            assert vs_all["n_neg"] > vs_normal["n_neg"]
    assert "NORMAL" in report["metric_definitions"]["recall_at_fpr"]
    assert "without the label" in report["metric_definitions"]["recall_at_fpr_all_negatives"]
    assert report["n_parameters"] == 3 * report["n_features"] + 3
    assert report["inference_cpu_batch32"]["backend"] == "tfidf"
    assert "previous" not in report["selection"]

    again = write_report(
        model_dir,
        processed,
        manifest_path,
        tmp_path / "second.json",
        n_resamples=20,
        previous_report=tmp_path / "report.json",
    )
    previous = again["selection"]["previous"]
    assert previous["model_id"] == report["model_id"]
    assert previous["scores"] == report["selection"]["scores"]
    assert previous["metrics"]["pr_auc_macro"] == report["metrics"]["pr_auc"]["macro"]["value"]
