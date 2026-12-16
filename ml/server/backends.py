"""Turns a model directory written by training into a scorer, after checking its artifacts."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.data.manifest import file_sha256
from ml.encoding import encode_windows
from ml.eval.metrics import FloatArray
from ml.train.baseline import LABELS, MANIFEST_FILE
from ml.train.baseline import load_model as load_tfidf

FAMILY_TFIDF = "tfidf_linear"
FAMILY_BERT = "rubert_tiny2"
BACKENDS = {FAMILY_TFIDF: ("tfidf",), FAMILY_BERT: ("onnx", "torch")}
BERT_MODELS_DIR = Path("var/models/rubert-tiny2")

# texts -> (len(texts), len(LABELS)) probabilities in LABELS order
Scorer = Callable[[Sequence[str]], FloatArray]
# encoded windows -> (windows, len(LABELS)) probabilities
Forward = Callable[[dict[str, NDArray[np.int64]]], FloatArray]
# A batch of long texts can make many windows; the model sees them this many at a time.
WINDOWS_PER_PASS = 64


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    family: str
    normalizer_version: str
    train_data_sha256: str
    backend: str
    score: Scorer


def newest_model_dir(models_dir: Path) -> Path:
    """Run ids are UTC timestamps, so the last directory name is the latest run."""
    runs = sorted(path for path in models_dir.iterdir() if (path / MANIFEST_FILE).is_file())
    if not runs:
        raise FileNotFoundError(f"no trained model with {MANIFEST_FILE} under {models_dir}")
    return runs[-1]


def select_backend(manifest: dict[str, Any], requested: str | None) -> str:
    """The requested backend, else the one the manifest names, else the family's own."""
    family = manifest["family"]
    if family not in BACKENDS:
        raise ValueError(f"unknown model family {family!r}")
    backend: str = requested or manifest.get("backend") or BACKENDS[family][-1]
    if backend not in BACKENDS[family]:
        raise ValueError(f"backend {backend!r} cannot run family {family}; use one of {BACKENDS[family]}")
    return backend


def load_model(model_dir: Path, backend: str | None = None, intra_op_threads: int = 0) -> LoadedModel:
    """Loads the model of model_dir; intra_op_threads = 0 leaves the runtime's default."""
    manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    chosen = select_backend(manifest, backend)
    if chosen == "tfidf":
        score = _tfidf_scorer(model_dir)
    elif chosen == "onnx":
        score = onnx_scorer(model_dir, manifest, intra_op_threads)
    else:
        score = torch_scorer(model_dir, manifest, intra_op_threads)
    return LoadedModel(
        model_id=manifest["model_id"],
        family=manifest["family"],
        normalizer_version=manifest["normalizer_version"],
        train_data_sha256=manifest["train_data_sha256"],
        backend=chosen,
        score=score,
    )


def _verified(model_dir: Path, name: str, expected_sha256: str) -> Path:
    path = model_dir / name
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"{path}: sha256 {actual}, manifest expects {expected_sha256}")
    return path


def _tfidf_scorer(model_dir: Path) -> Scorer:
    pipeline = load_tfidf(model_dir)

    def score(texts: Sequence[str]) -> FloatArray:
        return np.asarray(pipeline.predict_proba(texts), dtype=np.float64)

    return score


def onnx_scorer(model_dir: Path, manifest: dict[str, Any], intra_op_threads: int = 0) -> Scorer:
    import onnxruntime
    from transformers import AutoTokenizer

    if "onnx" not in manifest:
        raise ValueError(f"{model_dir}: no ONNX export in the manifest; run ml.train.export_onnx")
    path = _verified(model_dir, manifest["onnx"]["file"], manifest["onnx"]["sha256"])
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = intra_op_threads
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    max_length = int(manifest["max_length"])

    def forward(inputs: dict[str, NDArray[np.int64]]) -> FloatArray:
        logits = session.run(["logits"], inputs)[0]
        return _sigmoid(np.asarray(logits, dtype=np.float32))

    return window_max_scorer(forward, tokenizer, max_length)


def torch_scorer(model_dir: Path, manifest: dict[str, Any], intra_op_threads: int = 0) -> Scorer:
    _verified(model_dir, manifest["artifact"], manifest["artifact_sha256"])

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if intra_op_threads:
        torch.set_num_threads(intra_op_threads)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    max_length = int(manifest["max_length"])

    def forward(inputs: dict[str, NDArray[np.int64]]) -> FloatArray:
        batch = {name: torch.from_numpy(values) for name, values in inputs.items()}
        with torch.inference_mode():
            logits = model(**batch).logits
        return _sigmoid(logits.numpy())

    return window_max_scorer(forward, tokenizer, max_length)


def window_max_scorer(
    forward: Forward, tokenizer: Any, max_length: int, windows_per_pass: int = WINDOWS_PER_PASS
) -> Scorer:
    """Scores every window of max_length tokens of a text and keeps each label's highest score.

    The model reads max_length tokens. Truncating to them let a threat behind 150 filler words pass
    unread. Consecutive windows share a quarter of max_length, so a phrase up to that long is whole in
    one of them. A text that fits gets one window, scored as before.
    """

    def score(texts: Sequence[str]) -> FloatArray:
        inputs, owners = encode_windows(tokenizer, texts, max_length, max_length // 4)
        scores = np.full((len(texts), len(LABELS)), -np.inf)
        for start in range(0, len(owners), windows_per_pass):
            part = slice(start, start + windows_per_pass)
            window_scores = forward({name: values[part] for name, values in inputs.items()})
            np.maximum.at(scores, owners[part], window_scores)
        return scores

    return score


def _sigmoid(logits: NDArray[np.float32]) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), dtype=np.float64)


def score_in_batches(score: Scorer, texts: Sequence[str], batch_size: int = 64) -> FloatArray:
    """Scores any number of texts, in input order; batches are formed by length to limit padding."""
    order = np.argsort([len(text) for text in texts], kind="stable")
    scores = np.empty((len(texts), len(LABELS)), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        scores[rows] = score([texts[i] for i in rows])
    return scores
