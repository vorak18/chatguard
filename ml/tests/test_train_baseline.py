import ast
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ml.data.pipeline import run_pipeline
from ml.eval.baseline_report import write_report
from ml.tests.synthetic import SMOKE_DATASET, synthetic_lines, write_raw
from ml.train.baseline import BaselineConfig, load_model, train_baseline

ROOT = Path(__file__).resolve().parents[2]


def test_no_test_split_access() -> None:
    sources = sorted((ROOT / "ml" / "train").rglob("*.py"))
    assert sources, "ml/train has no modules"
    offenders: list[str] = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        if "test.parquet" in text:
            offenders.append(f"{path.name}: mentions test.parquet")
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and node.value == "test":
                offenders.append(f"{path.name}:{node.lineno}: string literal 'test'")
    assert offenders == []


def test_baseline_smoke(tmp_path: Path, deobf_binary: Path) -> None:
    raw = write_raw(tmp_path / "raw" / "dataset.txt", synthetic_lines(SMOKE_DATASET))
    processed = tmp_path / "processed"
    data_manifest_path = tmp_path / "data_manifest.json"
    data_manifest = run_pipeline(
        raw_path=raw,
        deobf_binary=deobf_binary,
        out_dir=processed,
        manifest_path=data_manifest_path,
        seed=1337,
    )

    model_dir = train_baseline(
        processed_dir=processed,
        data_manifest_path=data_manifest_path,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
        config=BaselineConfig(),
    )

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    splits = data_manifest["splits"]
    assert isinstance(splits, dict)
    assert manifest["family"] == "tfidf_linear"
    assert manifest["normalizer_version"] == data_manifest["normalizer_version"]
    assert manifest["train_data_sha256"] == splits["train"]["sha256"]
    assert manifest["val_data_sha256"] == splits["val"]["sha256"]
    assert manifest["labels"] == ["obscenity", "insult", "threat"]
    assert manifest["selection"]["metric"] == "macro_pr_auc"
    assert manifest["selection"]["split"] == "val"
    assert set(manifest["selection"]["scores"]) == {"0.5", "1.0", "2.0", "4.0"}
    assert manifest["selection"]["best_c"] in (0.5, 1.0, 2.0, 4.0)
    assert set(manifest["thresholds"]) == {"obscenity", "insult", "threat"}
    assert manifest["train_seconds"] > 0
    assert manifest["seed"] == 1337
    for label in ("obscenity", "insult", "threat"):
        loss = manifest["train_log_loss"][label]
        assert loss["model"] < loss["prior"], label
    assert (tmp_path / "runs" / manifest["run_id"] / "config.json").is_file()

    model = load_model(model_dir)
    texts = pq.read_table(processed / "val.parquet").column("text_norm").to_pylist()
    scores = model.predict_proba(texts)
    assert scores.shape == (len(texts), 3)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    report_path = tmp_path / "reports" / "baseline.json"
    report = write_report(
        model_dir=model_dir,
        processed_dir=processed,
        data_manifest_path=data_manifest_path,
        report_path=report_path,
        n_resamples=50,
    )
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert report["split"] == "test"
    assert report["data"]["test_sha256"] == splits["test"]["sha256"]
    assert report["data"]["rows"]["test"] == splits["test"]["rows"]
    metrics = report["metrics"]
    assert set(metrics["pr_auc"]) == {"obscenity", "insult", "threat", "macro"}
    assert 0.0 <= metrics["macro_f1"]["value"] <= 1.0
    for target in ("0.01", "0.05"):
        for label in ("obscenity", "insult", "threat"):
            entry = metrics["recall_at_fpr"][target][label]
            assert entry["fpr"] <= float(target)
            assert entry["n_pos"] > 0
            assert entry["n_neg"] > 0
    assert report["train_seconds"] == manifest["train_seconds"]
    assert report["hardware"]["cpu_cores"] >= 1
