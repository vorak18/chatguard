"""Training, export and the final report end to end on CPU, with a tiny randomly initialised BERT.

torch and transformers are imported inside the functions that train: see test_import_cost.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from ml.data.pipeline import run_pipeline
from ml.eval.baseline_report import write_report
from ml.server.backends import load_model
from ml.tests.synthetic import (
    ADJECTIVES,
    CLASS_WORDS,
    NOUNS,
    PLACES,
    SMOKE_DATASET,
    synthetic_lines,
    write_raw,
)

LABELS = ["obscenity", "insult", "threat"]


def tiny_base_model(directory: Path) -> Path:
    """A checkpoint in the layout of rubert-tiny2, small enough to train in seconds without network."""
    from transformers import BertConfig, BertModel, BertTokenizer

    words = [*ADJECTIVES, *NOUNS, *PLACES, *(w for group in CLASS_WORDS.values() for w in group)]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *dict.fromkeys(words)]
    directory.mkdir(parents=True)
    vocab_file = directory / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8", newline="\n")
    BertTokenizer(str(vocab_file), do_lower_case=False).save_pretrained(directory)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(directory)
    return directory


@pytest.mark.slow
def test_bert_smoke(tmp_path: Path, deobf_binary: Path) -> None:
    from ml.train.bert import BertTrainConfig, train_bert
    from ml.train.export_onnx import PARITY_TOLERANCE, export_onnx

    lines = synthetic_lines(SMOKE_DATASET)
    assert len(lines) == 200
    raw = write_raw(tmp_path / "raw" / "dataset.txt", lines)
    processed = tmp_path / "processed"
    data_manifest_path = tmp_path / "data_manifest.json"
    data_manifest = run_pipeline(raw, deobf_binary, processed, data_manifest_path, seed=1337)

    config = BertTrainConfig(
        model_name=str(tiny_base_model(tmp_path / "base")),
        revision=None,
        lr=1e-2,
        epochs=3,
        patience=3,
        batch_size=16,
        device="cpu",
    )
    model_dir = train_bert(
        processed_dir=processed,
        data_manifest_path=data_manifest_path,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
        config=config,
    )

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    splits = data_manifest["splits"]
    assert manifest["family"] == "rubert_tiny2"
    assert manifest["model_id"].startswith("rubert_tiny2-")
    assert manifest["labels"] == LABELS
    assert manifest["normalizer_version"] == data_manifest["normalizer_version"]
    assert manifest["train_data_sha256"] == splits["train"]["sha256"]
    assert manifest["val_data_sha256"] == splits["val"]["sha256"]
    assert manifest["device"]["type"] == "cpu"
    assert manifest["n_parameters"] > 0
    assert manifest["train_seconds"] > 0
    assert manifest["seed"] == 1337
    assert 2 < manifest["max_length"] <= config.max_length_cap
    assert set(manifest["thresholds"]) == set(LABELS)
    losses = [epoch["train_loss"] for epoch in manifest["epochs"]]
    assert losses[-1] < losses[0]
    assert manifest["selection"]["split"] == "val"
    assert manifest["selection"]["metric"] == "macro_pr_auc"
    best = manifest["selection"]["best_epoch"]
    scores = manifest["selection"]["scores"]
    assert scores[str(best)] == max(scores.values())
    assert (tmp_path / "runs" / manifest["run_id"] / "config.json").is_file()
    for name in LABELS:
        n_pos = splits["train"]["labels"][name.upper()]
        assert manifest["pos_weight"][name] == pytest.approx((splits["train"]["rows"] - n_pos) / n_pos)

    texts = pq.read_table(processed / "val.parquet").column("text_norm").to_pylist()
    torch_probs = load_model(model_dir).score(texts)
    assert torch_probs.shape == (len(texts), 3)
    assert np.all((torch_probs >= 0.0) & (torch_probs <= 1.0))

    max_diff = export_onnx(model_dir, processed, data_manifest_path)
    assert max_diff <= PARITY_TOLERANCE
    served = load_model(model_dir)
    assert served.backend == "onnx"
    assert load_model(model_dir, backend="torch").backend == "torch"
    assert np.max(np.abs(served.score(texts) - torch_probs)) <= PARITY_TOLERANCE
    assert np.max(np.abs(served.score(texts[:1]) - torch_probs[:1])) <= PARITY_TOLERANCE

    report: dict[str, Any] = write_report(
        model_dir=model_dir,
        processed_dir=processed,
        data_manifest_path=data_manifest_path,
        report_path=tmp_path / "rubert_tiny2.json",
        n_resamples=20,
    )
    assert report["family"] == "rubert_tiny2"
    assert report["backend"] == "onnx"
    assert report["device"]["type"] == "cpu"
    assert report["n_parameters"] == manifest["n_parameters"]
    assert report["train_seconds"] == manifest["train_seconds"]
    assert report["inference_cpu_batch32"]["median_ms"] > 0
    assert "recall_at_fpr_all_negatives" in report["metrics_test_dedup"]


def test_tampered_artifact_is_not_loaded(tmp_path: Path) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_bytes(b"not the trained weights")
    manifest = {
        "family": "rubert_tiny2",
        "model_id": "rubert_tiny2-x",
        "normalizer_version": "deobf/1",
        "train_data_sha256": "0" * 64,
        "artifact": artifact.name,
        "artifact_sha256": "0" * 64,
        "max_length": 16,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_model(tmp_path)
