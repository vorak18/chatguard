"""Final evaluation of a trained model on the test split -> ml/reports/<model>.json.

One report format for the TF-IDF baseline and rubert-tiny2. Thresholds come from the model
manifest, where they were chosen on val; nothing is tuned here.
"""

import argparse
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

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
    RecallAtFpr,
    average_precision,
    bootstrap_ci,
    f1_at_threshold,
    recall_at_fpr_vs_all,
    recall_at_fpr_vs_normal,
)
from ml.runinfo import git_commit, git_dirty, utc_now
from ml.server.backends import LoadedModel, load_model, newest_model_dir, score_in_batches
from ml.train.baseline import LABELS, MANIFEST_FILE, label_matrix

log = logging.getLogger(__name__)

REPORT_VERSION = 2
FPR_TARGETS = (0.01, 0.05)
CONFIDENCE = 0.95
NEAR_DUP_KEY = r"[\W_]+"
LATENCY_BATCH = 32
LATENCY_BATCHES = 200
LATENCY_WARMUP = 5

METRIC_DEFINITIONS = {
    "recall_at_fpr": "negatives are NORMAL rows only; rows toxic for another label are left out",
    "recall_at_fpr_all_negatives": "negatives are all rows without the label, other toxic rows included",
    "metrics_test_dedup": (
        "the same metrics on test without near_dup_rows, the test rows whose text_norm equals a train "
        f"one once {NEAR_DUP_KEY} is removed from both"
    ),
}


def near_dup_mask(texts: Sequence[str], train_texts: Sequence[str]) -> BoolArray:
    """True where a text differs from some train text only in spaces, punctuation or underscores."""
    pattern = re.compile(NEAR_DUP_KEY)
    seen = {pattern.sub("", text) for text in train_texts}
    return np.array([pattern.sub("", text) in seen for text in texts], dtype=bool)


def write_report(
    model_dir: Path,
    processed_dir: Path,
    data_manifest_path: Path,
    report_path: Path,
    n_resamples: int = 1000,
    seed: int = 1337,
    previous_report: Path | None = None,
) -> dict[str, Any]:
    """Scores the test split, writes the JSON report and returns it.

    Every metric carries its sample sizes and a stratified bootstrap 95% interval; strata are the
    label combinations, so each resample keeps the split's label mix. `previous_report` is the report
    this one replaces; its selection and headline numbers are kept under selection.previous.
    """
    model_manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    data_manifest = read_manifest(data_manifest_path)
    if model_manifest["train_data_sha256"] != split_sha256(data_manifest, "train"):
        raise ManifestMismatchError(
            f"model {model_manifest['model_id']} was trained on train split "
            f"{model_manifest['train_data_sha256']}, manifest has {split_sha256(data_manifest, 'train')}"
        )
    train = load_split(processed_dir, "train", data_manifest_path)
    table = load_split(processed_dir, "test", data_manifest_path)
    texts = table.column("text_norm").to_pylist()
    y = label_matrix(table)
    model = load_model(model_dir)
    probs = score_in_batches(model.score, texts)
    _, strata = np.unique(np.asarray(table.column("labels").to_pylist()), return_inverse=True)
    thresholds = [float(model_manifest["thresholds"][label]) for label in LABELS]
    duplicated = near_dup_mask(texts, train.column("text_norm").to_pylist())
    kept = ~duplicated

    def block(rows: BoolArray) -> dict[str, Any]:
        return metrics_block(y[rows], probs[rows], strata[rows], thresholds, n_resamples, seed)

    splits = data_manifest["splits"]
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "model_id": model_manifest["model_id"],
        "family": model_manifest["family"],
        "backend": model.backend,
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
        "selection": dict(model_manifest["selection"]),
        "thresholds": dict(zip(LABELS, thresholds, strict=True)),
        "thresholds_source": "val",
        "metric_definitions": METRIC_DEFINITIONS,
        "metrics": block(np.ones(len(texts), dtype=bool)),
        "metrics_test_dedup": {
            "near_dup_rows": int(duplicated.sum()),
            "rows": int(kept.sum()),
            **block(kept),
        },
        "bootstrap": {
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "strata": "label combination",
        },
        "train_seconds": model_manifest["train_seconds"],
        "n_parameters": parameter_count(model_manifest),
        "inference_cpu_batch32": latency(model, processed_dir, data_manifest_path, seed),
        "hardware": model_manifest["hardware"],
        "libraries": model_manifest["libraries"],
    }
    for key in ("fit_seconds", "n_features", "device", "max_length", "epochs", "base_model"):
        if key in model_manifest:
            report[key] = model_manifest[key]
    if previous_report is not None:
        report["selection"]["previous"] = summary(previous_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("report written to %s", report_path)
    return report


def parameter_count(model_manifest: dict[str, Any]) -> int:
    if "n_parameters" in model_manifest:
        return int(model_manifest["n_parameters"])
    # One weight per feature and label plus the intercepts of the one-vs-rest regression.
    return int(model_manifest["n_features"]) * len(LABELS) + len(LABELS)


def latency(model: LoadedModel, processed_dir: Path, data_manifest_path: Path, seed: int) -> dict[str, Any]:
    """Wall time of one batch of 32 val texts, tokenization included, on this machine's CPU."""
    texts = load_split(processed_dir, "val", data_manifest_path).column("text_norm").to_pylist()
    rng = np.random.default_rng(seed)
    millis: list[float] = []
    for i in range(LATENCY_WARMUP + LATENCY_BATCHES):
        batch = [texts[j] for j in rng.integers(len(texts), size=LATENCY_BATCH)]
        started = time.perf_counter()
        model.score(batch)
        if i >= LATENCY_WARMUP:
            millis.append((time.perf_counter() - started) * 1e3)
    median, p95 = np.percentile(millis, [50, 95])
    return {
        "backend": model.backend,
        "batch_size": LATENCY_BATCH,
        "n_batches": LATENCY_BATCHES,
        "texts": "val",
        "intra_op_threads": "runtime default",
        "median_ms": float(median),
        "p95_ms": float(p95),
    }


def summary(report_path: Path) -> dict[str, Any]:
    """Selection and headline test numbers of the report being replaced."""
    old = json.loads(report_path.read_text(encoding="utf-8"))
    metrics, selection = old["metrics"], old["selection"]
    return {
        "model_id": old["model_id"],
        **{key: selection[key] for key in ("best_c", "best_epoch", "scores", "by_label") if key in selection},
        "thresholds": old["thresholds"],
        "metrics": {
            "pr_auc_macro": metrics["pr_auc"]["macro"]["value"],
            "pr_auc": {label: metrics["pr_auc"][label]["value"] for label in LABELS},
            "macro_f1": metrics["macro_f1"]["value"],
            "recall_at_fpr": {
                target: {label: entry[label]["recall"] for label in LABELS}
                for target, entry in metrics["recall_at_fpr"].items()
            },
        },
    }


def metrics_block(
    y: BoolArray,
    probs: FloatArray,
    strata: NDArray[np.intp],
    thresholds: list[float],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    normal = ~y.any(axis=1)

    def ci(statistic: Callable[[IndexArray], float]) -> list[float]:
        low, high = bootstrap_ci(
            statistic, len(y), n_resamples=n_resamples, seed=seed, confidence=CONFIDENCE, strata=strata
        )
        return [low, high]

    def vs_normal(idx: IndexArray, label: int, target: float) -> RecallAtFpr:
        return recall_at_fpr_vs_normal(y[idx], probs[idx], normal[idx], label, target)

    def vs_all(idx: IndexArray, label: int, target: float) -> RecallAtFpr:
        return recall_at_fpr_vs_all(y[idx], probs[idx], label, target)

    return {
        "pr_auc": pr_auc_section(y, probs, ci),
        "macro_f1": macro_f1_section(y, probs, thresholds, ci),
        "recall_at_fpr": {str(t): recall_section(len(y), vs_normal, t, ci) for t in FPR_TARGETS},
        "recall_at_fpr_all_negatives": {str(t): recall_section(len(y), vs_all, t, ci) for t in FPR_TARGETS},
    }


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
    n: int, measure: Callable[[IndexArray, int, float], RecallAtFpr], target: float, ci: CiFn
) -> dict[str, Any]:
    section: dict[str, Any] = {}
    for j, label in enumerate(LABELS):
        result = measure(np.arange(n), j, target)

        def recall(idx: IndexArray, j: int = j) -> float:
            return measure(idx, j, target).recall

        section[label] = {
            "recall": result.recall,
            "ci95": ci(recall),
            "threshold": result.threshold,
            "fpr": result.fpr,
            "n_pos": result.n_pos,
            "n_neg": result.n_neg,
        }
    return section


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.eval.baseline_report", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="default: newest run under --models-dir")
    parser.add_argument("--models-dir", type=Path, default=Path("var/models/baseline"))
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=Path("ml/reports/baseline.json"))
    parser.add_argument(
        "--previous-report", type=Path, help="kept in the new report under selection.previous"
    )
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = args.model_dir or newest_model_dir(args.models_dir)
    report = write_report(
        model_dir,
        args.processed,
        args.data_manifest,
        args.report,
        args.resamples,
        args.seed,
        args.previous_report,
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
