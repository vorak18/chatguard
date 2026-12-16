"""Baseline: char_wb TF-IDF + one-vs-rest logistic regression, C and thresholds chosen on val.

Reads only the train and val splits. The final evaluation lives in ml.eval.baseline_report.
"""

import argparse
import json
import logging
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from ml.data.manifest import (
    DEFAULT_MANIFEST,
    DEFAULT_PROCESSED,
    file_sha256,
    load_split,
    read_manifest,
    split_sha256,
)
from ml.eval.metrics import BoolArray, FloatArray, best_f1_threshold, binary_log_loss, pr_auc_by_label
from ml.runinfo import git_commit, git_dirty, hardware, library_versions, utc_now

log = logging.getLogger(__name__)

# Output columns of predict_proba, in the order of the proto Prediction fields.
LABELS = ("obscenity", "insult", "threat")
FAMILY = "tfidf_linear"
MODEL_FILE = "model.joblib"
MANIFEST_FILE = "manifest.json"
MANIFEST_FORMAT = 1


@dataclass(frozen=True)
class BaselineConfig:
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (1, 5)
    sublinear_tf: bool = True
    min_df: int = 3
    c_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    class_weight: str = "balanced"
    solver: str = "lbfgs"
    max_iter: int = 1000
    seed: int = 1337


@dataclass(frozen=True)
class FitResult:
    model: Any  # sklearn Pipeline: texts -> (n, len(LABELS)) probabilities
    best_c: float
    val_pr_auc: dict[str, dict[str, float]]  # str(C) -> PR-AUC per label and macro on val
    thresholds: dict[str, float]  # F1-optimal on val, per label
    fit_seconds: dict[str, float]
    n_iter: dict[str, list[int]]  # str(C) -> solver iterations per label
    n_features: int


def label_matrix(table: Any) -> BoolArray:
    columns = [np.asarray(table.column(label).to_pylist(), dtype=bool) for label in LABELS]
    return np.column_stack(columns)


def fit_baseline(
    train_texts: Sequence[str],
    y_train: BoolArray,
    val_texts: Sequence[str],
    y_val: BoolArray,
    config: BaselineConfig,
) -> FitResult:
    """Fits the vectorizer once on train, then one classifier per C; the best macro PR-AUC on val wins.

    C is the inverse regularization strength of the task statement; sklearn 1.10 takes alpha = 1/C.
    On equal macro PR-AUC the smaller C, the stronger regularization, is kept.
    """
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer=config.analyzer,
        ngram_range=config.ngram_range,
        sublinear_tf=config.sublinear_tf,
        min_df=config.min_df,
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    fit_seconds = {"vectorizer": time.perf_counter() - started}
    log.info(
        "tf-idf: %d features from %d texts in %.1fs",
        x_train.shape[1],
        x_train.shape[0],
        fit_seconds["vectorizer"],
    )

    best: tuple[float, float, Any, FloatArray] | None = None
    val_pr_auc: dict[str, dict[str, float]] = {}
    n_iter: dict[str, list[int]] = {}
    for c in config.c_grid:
        started = time.perf_counter()
        classifier = OneVsRestClassifier(
            LogisticRegression(
                alpha=1.0 / c,
                class_weight=config.class_weight,
                solver=config.solver,
                max_iter=config.max_iter,
                random_state=config.seed,
            )
        )
        classifier.fit(x_train, y_train.astype(np.int64))
        fit_seconds[f"C={c}"] = time.perf_counter() - started
        n_iter[str(c)] = [int(estimator.n_iter_[0]) for estimator in classifier.estimators_]
        if max(n_iter[str(c)]) >= config.max_iter:
            log.warning("C=%s: solver hit max_iter=%d, iterations %s", c, config.max_iter, n_iter[str(c)])
        probs = np.asarray(classifier.predict_proba(x_val), dtype=np.float64)
        scores = pr_auc_by_label(y_val, probs, LABELS)
        val_pr_auc[str(c)] = scores
        log.info("C=%s: val macro PR-AUC %.4f in %.1fs", c, scores["macro"], fit_seconds[f"C={c}"])
        if best is None or scores["macro"] > best[1]:
            best = (c, scores["macro"], classifier, probs)
    assert best is not None, "c_grid is empty"
    best_c, _, classifier, val_probs = best

    thresholds = {label: best_f1_threshold(y_val[:, j], val_probs[:, j]) for j, label in enumerate(LABELS)}
    return FitResult(
        model=Pipeline([("tfidf", vectorizer), ("classifier", classifier)]),
        best_c=best_c,
        val_pr_auc=val_pr_auc,
        thresholds=thresholds,
        fit_seconds=fit_seconds,
        n_iter=n_iter,
        n_features=int(x_train.shape[1]),
    )


def train_baseline(
    processed_dir: Path,
    data_manifest_path: Path,
    models_dir: Path,
    runs_dir: Path,
    config: BaselineConfig,
) -> Path:
    """Trains, saves the model with its manifest under models_dir/<run_id>/ and returns that directory."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    data_manifest = read_manifest(data_manifest_path)
    train = load_split(processed_dir, "train", data_manifest_path)
    val = load_split(processed_dir, "val", data_manifest_path)
    train_texts = train.column("text_norm").to_pylist()
    val_texts = val.column("text_norm").to_pylist()
    y_train, y_val = label_matrix(train), label_matrix(val)

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    model_dir = models_dir / run_id
    run_dir = runs_dir / run_id
    model_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    started = time.perf_counter()
    result = fit_baseline(train_texts, y_train, val_texts, y_val, config)
    train_seconds = time.perf_counter() - started

    train_probs = np.asarray(result.model.predict_proba(train_texts), dtype=np.float64)
    train_log_loss = {
        label: {
            "model": binary_log_loss(y_train[:, j], train_probs[:, j]),
            "prior": binary_log_loss(y_train[:, j], np.full(len(train_texts), y_train[:, j].mean())),
        }
        for j, label in enumerate(LABELS)
    }

    joblib.dump(result.model, model_dir / MODEL_FILE)
    manifest = {
        "format_version": MANIFEST_FORMAT,
        "model_id": f"{FAMILY}-{run_id}",
        "run_id": run_id,
        "family": FAMILY,
        "artifact": MODEL_FILE,
        "artifact_sha256": file_sha256(model_dir / MODEL_FILE),
        "labels": list(LABELS),
        "normalizer_version": data_manifest["normalizer_version"],
        "train_data_sha256": split_sha256(data_manifest, "train"),
        "val_data_sha256": split_sha256(data_manifest, "val"),
        "raw_data_sha256": data_manifest["raw_sha256"],
        "n_train": len(train_texts),
        "n_val": len(val_texts),
        "n_features": result.n_features,
        "config": asdict(config),
        "selection": {
            "metric": "macro_pr_auc",
            "split": "val",
            "scores": {c: scores["macro"] for c, scores in result.val_pr_auc.items()},
            "by_label": result.val_pr_auc,
            "best_c": result.best_c,
            "n_iter": result.n_iter,
        },
        "thresholds": result.thresholds,
        "thresholds_objective": "max_f1_per_label_on_val",
        "train_log_loss": train_log_loss,
        "train_seconds": train_seconds,
        "fit_seconds": result.fit_seconds,
        "seed": config.seed,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "created_at": utc_now(),
        "hardware": hardware(),
        "libraries": library_versions("scikit-learn", "numpy", "scipy", "pyarrow", "joblib"),
    }
    (model_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("model %s written to %s, %.1fs", manifest["model_id"], model_dir, train_seconds)
    return model_dir


def load_model(model_dir: Path) -> Any:
    """Loads the pipeline after checking the artifact sha256 against the model manifest."""
    manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    artifact = model_dir / manifest["artifact"]
    actual = file_sha256(artifact)
    if actual != manifest["artifact_sha256"]:
        raise ValueError(f"{artifact}: sha256 {actual}, manifest expects {manifest['artifact_sha256']}")
    return joblib.load(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.train.baseline", description=__doc__)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--models-dir", type=Path, default=Path("var/models/baseline"))
    parser.add_argument("--runs-dir", type=Path, default=Path("var/runs"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--c-grid", type=float, nargs="+", default=list(BaselineConfig.c_grid))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = train_baseline(
        processed_dir=args.processed,
        data_manifest_path=args.data_manifest,
        models_dir=args.models_dir,
        runs_dir=args.runs_dir,
        config=BaselineConfig(seed=args.seed, c_grid=tuple(args.c_grid)),
    )
    print(model_dir.as_posix())


if __name__ == "__main__":
    main()
