"""Final evaluation of a trained baseline on the test split -> ml/reports/baseline.json.

Thresholds come from the model manifest, where they were chosen on val; nothing is tuned here.
"""

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ml.data.manifest import (
    DEFAULT_MANIFEST,
    DEFAULT_PROCESSED,
    ManifestMismatchError,
    load_split,
    read_manifest,
    split_sha256,
)
from ml.eval.metrics import (
    BoolArray,
    FloatArray,
    IndexArray,
    average_precision,
    bootstrap_ci,
    f1_at_threshold,
    recall_at_fpr_vs_normal,
)
from ml.runinfo import git_commit, git_dirty, utc_now
from ml.train.baseline import LABELS, MANIFEST_FILE, label_matrix, load_model

log = logging.getLogger(__name__)

REPORT_VERSION = 1
FPR_TARGETS = (0.01, 0.05)
CONFIDENCE = 0.95


def write_report(
    model_dir: Path,
    processed_dir: Path,
    data_manifest_path: Path,
    report_path: Path,
    n_resamples: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Scores the test split, writes the JSON report and returns it.

    Every metric carries its sample sizes and a stratified bootstrap 95% interval; strata are the
    label combinations, so each resample keeps the test split's label mix.
    """
    model_manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    data_manifest = read_manifest(data_manifest_path)
    if model_manifest["train_data_sha256"] != split_sha256(data_manifest, "train"):
        raise ManifestMismatchError(
            f"model {model_manifest['model_id']} was trained on train split "
            f"{model_manifest['train_data_sha256']}, manifest has {split_sha256(data_manifest, 'train')}"
        )
    table = load_split(processed_dir, "test", data_manifest_path)
    texts = table.column("text_norm").to_pylist()
    y = label_matrix(table)
    normal = ~y.any(axis=1)
    probs = np.asarray(load_model(model_dir).predict_proba(texts), dtype=np.float64)
    _, strata = np.unique(np.asarray(table.column("labels").to_pylist()), return_inverse=True)
    thresholds = [float(model_manifest["thresholds"][label]) for label in LABELS]

    def ci(statistic: Callable[[IndexArray], float]) -> list[float]:
        low, high = bootstrap_ci(
            statistic, len(texts), n_resamples=n_resamples, seed=seed, confidence=CONFIDENCE, strata=strata
        )
        return [low, high]

    metrics = {
        "pr_auc": pr_auc_section(y, probs, ci),
        "macro_f1": macro_f1_section(y, probs, thresholds, ci),
        "recall_at_fpr": {
            str(target): recall_section(y, probs, normal, target, ci) for target in FPR_TARGETS
        },
    }
    splits = data_manifest["splits"]
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "model_id": model_manifest["model_id"],
        "family": model_manifest["family"],
        "split": "test",
        "generated_at": utc_now(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "data": {
            "raw_sha256": data_manifest["raw_sha256"],
            "normalizer_version": data_manifest["normalizer_version"],
            "train_sha256": split_sha256(data_manifest, "train"),
            "val_sha256": split_sha256(data_manifest, "val"),
            "test_sha256": split_sha256(data_manifest, "test"),
            "rows": {name: entry["rows"] for name, entry in splits.items()},
            "test_labels": splits["test"]["labels"],
        },
        "selection": model_manifest["selection"],
        "thresholds": dict(zip(LABELS, thresholds, strict=True)),
        "thresholds_source": "val",
        "metrics": metrics,
        "bootstrap": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "strata": "label combination",
        },
        "train_seconds": model_manifest["train_seconds"],
        "fit_seconds": model_manifest["fit_seconds"],
        "n_features": model_manifest["n_features"],
        "hardware": model_manifest["hardware"],
        "libraries": model_manifest["libraries"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("report written to %s", report_path)
    return report


CiFn = Callable[[Callable[[IndexArray], float]], list[float]]


def pr_auc_section(y: BoolArray, probs: FloatArray, ci: CiFn) -> dict[str, Any]:
    section: dict[str, Any] = {}
    for j, label in enumerate(LABELS):

        def ap(idx: IndexArray, j: int = j) -> float:
            return average_precision(y[idx, j], probs[idx, j])

        section[label] = {"value": ap(np.arange(len(y))), "ci95": ci(ap), "n_pos": int(y[:, j].sum())}

    def macro(idx: IndexArray) -> float:
        return float(np.mean([average_precision(y[idx, j], probs[idx, j]) for j in range(len(LABELS))]))

    section["macro"] = {"value": macro(np.arange(len(y))), "ci95": ci(macro), "n": len(y)}
    return section


def macro_f1_section(y: BoolArray, probs: FloatArray, thresholds: list[float], ci: CiFn) -> dict[str, Any]:
    def macro(idx: IndexArray) -> float:
        return float(
            np.mean([f1_at_threshold(y[idx, j], probs[idx, j], t) for j, t in enumerate(thresholds)])
        )

    by_label: dict[str, Any] = {}
    for j, (label, t) in enumerate(zip(LABELS, thresholds, strict=True)):
        predicted = probs[:, j] >= t
        tp = int(np.count_nonzero(predicted & y[:, j]))
        by_label[label] = {
            "f1": f1_at_threshold(y[:, j], probs[:, j], t),
            "precision": tp / max(int(predicted.sum()), 1),
            "recall": tp / int(y[:, j].sum()),
            "threshold": t,
            "n_pos": int(y[:, j].sum()),
            "n_predicted": int(predicted.sum()),
        }
    return {"value": macro(np.arange(len(y))), "ci95": ci(macro), "n": len(y), "by_label": by_label}


def recall_section(
    y: BoolArray, probs: FloatArray, normal: BoolArray, target: float, ci: CiFn
) -> dict[str, Any]:
    section: dict[str, Any] = {}
    for j, label in enumerate(LABELS):
        result = recall_at_fpr_vs_normal(y, probs, normal, j, target)

        def recall(idx: IndexArray, j: int = j) -> float:
            return recall_at_fpr_vs_normal(y[idx], probs[idx], normal[idx], j, target).recall

        section[label] = {
            "recall": result.recall,
            "ci95": ci(recall),
            "threshold": result.threshold,
            "fpr": result.fpr,
            "n_pos": result.n_pos,
            "n_neg": result.n_neg,
        }
    return section


def newest_model_dir(models_dir: Path) -> Path:
    runs = sorted(path for path in models_dir.iterdir() if (path / MANIFEST_FILE).is_file())
    if not runs:
        raise FileNotFoundError(f"no trained model with {MANIFEST_FILE} under {models_dir}")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.eval.baseline_report", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="default: newest run under var/models/baseline")
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=Path("ml/reports/baseline.json"))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = args.model_dir or newest_model_dir(Path("var/models/baseline"))
    report = write_report(
        model_dir, args.processed, args.data_manifest, args.report, args.resamples, args.seed
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
