"""rubert-tiny2 with three sigmoid heads: fit on train, early stopping and thresholds on val.

Reads only the train and val splits. The final evaluation lives in ml.eval.baseline_report.
"""

import argparse
import json
import logging
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ml.data.manifest import (
    DEFAULT_MANIFEST,
    DEFAULT_PROCESSED,
    file_sha256,
    load_split,
    read_manifest,
    split_sha256,
)
from ml.encoding import encode
from ml.eval.metrics import BoolArray, FloatArray, best_f1_threshold, pr_auc_by_label
from ml.runinfo import git_commit, git_dirty, hardware, library_versions, utc_now
from ml.train.baseline import LABELS, MANIFEST_FILE, MANIFEST_FORMAT, label_matrix

log = logging.getLogger(__name__)

FAMILY = "rubert_tiny2"
WEIGHTS_FILE = "model.safetensors"
LOG_EVERY_STEPS = 500


@dataclass(frozen=True)
class BertTrainConfig:
    model_name: str = "cointegrated/rubert-tiny2"
    revision: str | None = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"  # hub commit of model_name
    max_length_cap: int = 256
    length_percentile: float = 99.0  # of train token lengths, specials included
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.06  # of the steps of all epochs
    epochs: int = 4
    patience: int = 1  # epochs without a better val macro PR-AUC before stopping
    batch_size: int = 32
    eval_batch_size: int = 128
    max_grad_norm: float = 1.0
    device: str = "auto"
    seed: int = 1337


def seed_everything(seed: int) -> None:
    # Deterministic cuBLAS needs this before the first CUDA call.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def describe_device(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"type": device.type, "torch": torch.__version__, "precision": "fp32"}
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        info |= {
            "name": torch.cuda.get_device_name(device),
            "compute_capability": f"sm_{major}{minor}",
            "cuda_runtime": torch.version.cuda,
            "wheel_arch_list": torch.cuda.get_arch_list(),
        }
    return info


def max_length_of(tokenizer: Any, texts: Sequence[str], percentile: float, cap: int) -> tuple[int, int]:
    """(max_length to use, the percentile of token lengths it was derived from)."""
    lengths = np.array([len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]])
    at_percentile = math.ceil(float(np.percentile(lengths, percentile)))
    return min(at_percentile, cap), at_percentile


def positive_weights(y: BoolArray) -> FloatArray:
    n_pos = y.sum(axis=0)
    if np.any(n_pos == 0):
        raise ValueError(f"a label has no positive train rows: {dict(zip(LABELS, n_pos, strict=True))}")
    return np.asarray((len(y) - n_pos) / n_pos, dtype=np.float64)


def predict(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> FloatArray:
    """Sigmoid scores in input order; batches are formed by length to keep padding short."""
    model.eval()
    order = np.argsort([len(text) for text in texts], kind="stable")
    scores = np.empty((len(texts), len(LABELS)), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = _tensors(encode(tokenizer, [texts[i] for i in rows], max_length), device)
            scores[rows] = torch.sigmoid(model(**batch).logits).double().cpu().numpy()
    return scores


def _tensors(batch: dict[str, NDArray[np.int64]], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.from_numpy(values).to(device) for name, values in batch.items()}


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    epochs: list[dict[str, Any]]  # train_loss, val PR-AUC by label and seconds of every epoch
    thresholds: dict[str, float]  # F1-optimal on val at the best epoch


def fit(
    model: Any,
    tokenizer: Any,
    train_texts: Sequence[str],
    y_train: BoolArray,
    val_texts: Sequence[str],
    y_val: BoolArray,
    max_length: int,
    config: BertTrainConfig,
    device: torch.device,
) -> FitResult:
    """Trains in fp32 and leaves `model` holding the weights of the best val epoch."""
    pos_weight = torch.tensor(positive_weights(y_train), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_texts) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, round(total_steps * config.warmup_fraction), total_steps
    )
    targets = torch.from_numpy(y_train.astype(np.float32))
    shuffle = np.random.default_rng(config.seed)

    history: list[dict[str, Any]] = []
    best_score, best_epoch, best_state = -math.inf, 0, None
    best_probs: FloatArray | None = None
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        order = shuffle.permutation(len(train_texts))
        loss_sum = 0.0
        for step, start in enumerate(range(0, len(order), config.batch_size), start=1):
            rows = order[start : start + config.batch_size]
            batch = _tensors(encode(tokenizer, [train_texts[i] for i in rows], max_length), device)
            loss = loss_fn(model(**batch).logits, targets[torch.from_numpy(rows)].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(rows)
            if step % LOG_EVERY_STEPS == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch, step, steps_per_epoch, loss.item())
        train_loss = loss_sum / len(order)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"train loss is {train_loss} at epoch {epoch}")

        probs = predict(model, tokenizer, val_texts, max_length, config.eval_batch_size, device)
        scores = pr_auc_by_label(y_val, probs, LABELS)
        seconds = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": train_loss, "val_pr_auc": scores, "seconds": seconds})
        log.info(
            "epoch %d: train loss %.4f, val macro PR-AUC %.4f, %.1fs",
            epoch,
            train_loss,
            scores["macro"],
            seconds,
        )
        if scores["macro"] > best_score:
            best_score, best_epoch, best_probs = scores["macro"], epoch, probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config.patience:
            log.info("early stop: no improvement since epoch %d", best_epoch)
            break

    assert best_state is not None and best_probs is not None, "epochs must be at least 1"
    model.load_state_dict(best_state)
    thresholds = {label: best_f1_threshold(y_val[:, j], best_probs[:, j]) for j, label in enumerate(LABELS)}
    return FitResult(best_epoch=best_epoch, epochs=history, thresholds=thresholds)


def train_bert(
    processed_dir: Path,
    data_manifest_path: Path,
    models_dir: Path,
    runs_dir: Path,
    config: BertTrainConfig,
) -> Path:
    """Trains, saves weights, tokenizer and manifest under models_dir/<run_id>/ and returns it."""
    seed_everything(config.seed)
    device = resolve_device(config.device)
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

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        revision=config.revision,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)),
        label2id={label: j for j, label in enumerate(LABELS)},
        dtype=torch.float32,
    ).to(device)
    # Starts after loading: a first download of the base model is not training time.
    started = time.perf_counter()
    max_length, at_percentile = max_length_of(
        tokenizer, train_texts, config.length_percentile, config.max_length_cap
    )
    log.info("max_length %d (p%g of train is %d)", max_length, config.length_percentile, at_percentile)
    result = fit(model, tokenizer, train_texts, y_train, val_texts, y_val, max_length, config, device)
    train_seconds = time.perf_counter() - started

    model.cpu().save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    manifest = {
        "format_version": MANIFEST_FORMAT,
        "model_id": f"{FAMILY}-{run_id}",
        "run_id": run_id,
        "family": FAMILY,
        "backend": "torch",
        "artifact": WEIGHTS_FILE,
        "artifact_sha256": file_sha256(model_dir / WEIGHTS_FILE),
        "base_model": {"name": config.model_name, "revision": config.revision},
        "labels": list(LABELS),
        "normalizer_version": data_manifest["normalizer_version"],
        "train_data_sha256": split_sha256(data_manifest, "train"),
        "val_data_sha256": split_sha256(data_manifest, "val"),
        "raw_data_sha256": data_manifest["raw_sha256"],
        "n_train": len(train_texts),
        "n_val": len(val_texts),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "max_length": max_length,
        "train_length_percentile": {"percentile": config.length_percentile, "tokens": at_percentile},
        "pos_weight": dict(zip(LABELS, positive_weights(y_train).tolist(), strict=True)),
        "config": asdict(config),
        "epochs": result.epochs,
        "selection": {
            "metric": "macro_pr_auc",
            "split": "val",
            "scores": {str(e["epoch"]): e["val_pr_auc"]["macro"] for e in result.epochs},
            "by_label": {str(e["epoch"]): e["val_pr_auc"] for e in result.epochs},
            "best_epoch": result.best_epoch,
        },
        "thresholds": result.thresholds,
        "thresholds_objective": "max_f1_per_label_on_val",
        "train_seconds": train_seconds,
        "device": describe_device(device),
        "seed": config.seed,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "created_at": utc_now(),
        "hardware": hardware(),
        "libraries": library_versions("torch", "transformers", "tokenizers", "numpy", "pyarrow"),
    }
    (model_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("model %s written to %s, %.1fs", manifest["model_id"], model_dir, train_seconds)
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.train.bert", description=__doc__)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--models-dir", type=Path, default=Path("var/models/rubert-tiny2"))
    parser.add_argument("--runs-dir", type=Path, default=Path("var/runs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = train_bert(
        processed_dir=args.processed,
        data_manifest_path=args.data_manifest,
        models_dir=args.models_dir,
        runs_dir=args.runs_dir,
        config=BertTrainConfig(device=args.device, seed=args.seed),
    )
    print(model_dir.as_posix())


if __name__ == "__main__":
    main()
