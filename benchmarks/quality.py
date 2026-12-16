"""Model quality on clean, obfuscated and de-obfuscated messages, and the de-obfuscator's own rates.

Every value comes with a 95% percentile bootstrap interval over messages: the variants of one message
made by different families move together, so the pooled "all" rows resample messages, not rows.
The sample is balanced (as many toxic as NORMAL messages), so PR-AUC here is not comparable with PR-AUC
on the whole test split. recall_at_fpr re-chooses its threshold on the NORMAL rows of the same
condition; recall_at_policy and fpr_at_policy keep the thresholds of configs/policy.yaml.
"""

import json
import logging
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks.adversarial.generate import CLEAN
from benchmarks.adversarial.perturb import FAMILIES
from ml.eval.metrics import (
    BoolArray,
    FloatArray,
    IndexArray,
    average_precision,
    bootstrap_ci,
    recall_at_fpr_vs_normal,
)
from ml.server.backends import Scorer, score_in_batches
from ml.train.baseline import LABELS

log = logging.getLogger(__name__)

FPR_TARGETS = (0.01, 0.05)
N_RESAMPLES = 1000
BOOTSTRAP_SEED = 1337
CONFIDENCE = 0.95
ALL = "all"
MACRO_RECALL = "recall_at_fpr_1pct_macro"

Statistic = Callable[[BoolArray, FloatArray], float]


@dataclass(frozen=True)
class Sample:
    ids: tuple[str, ...]
    labels: tuple[str, ...]  # "NORMAL" or the toxic labels, comma separated
    y: BoolArray  # one column per LABELS
    clean: tuple[str, ...]
    families: Mapping[str, tuple[str, ...]]


def load_sample(directory: Path) -> Sample:
    def read(name: str) -> list[dict[str, str]]:
        with (directory / f"{name}.jsonl").open(encoding="utf-8") as lines:
            return [json.loads(line) for line in lines]

    clean = read(CLEAN)
    ids = tuple(record["id"] for record in clean)
    families = {}
    for family in FAMILIES:
        records = read(family)
        if tuple(record["id"] for record in records) != ids:
            raise ValueError(f"{family}.jsonl does not hold the messages of clean.jsonl in the same order")
        families[family] = tuple(record["text"] for record in records)
    y = np.array(
        [[label.upper() in record["labels"].split(",") for label in LABELS] for record in clean], dtype=bool
    )
    return Sample(
        ids=ids,
        labels=tuple(record["labels"] for record in clean),
        y=y,
        clean=tuple(record["text"] for record in clean),
        families=families,
    )


def normalized_sample(sample: Sample, normalize: Callable[[Sequence[str]], list[str]]) -> Sample:
    return replace(
        sample,
        clean=tuple(normalize(sample.clean)),
        families={family: tuple(normalize(texts)) for family, texts in sample.families.items()},
    )


def _pr_auc(j: int) -> Statistic:
    return lambda y, scores: average_precision(y[:, j], scores[:, j])


def _recall_at_fpr(j: int, target: float) -> Statistic:
    return lambda y, scores: recall_at_fpr_vs_normal(y, scores, ~y.any(axis=1), j, target).recall


def _mean(parts: Sequence[Statistic]) -> Statistic:
    return lambda y, scores: float(np.mean([part(y, scores) for part in parts]))


def _fired(scores: FloatArray, thresholds: Mapping[str, float]) -> BoolArray:
    """Any label over its threshold, compared in float32 as the service does."""
    columns = [LABELS.index(label) for label in thresholds]
    limits = np.array(list(thresholds.values()), dtype=np.float32)
    return np.asarray((scores[:, columns].astype(np.float32) >= limits).any(axis=1), dtype=bool)


def _statistics(y: BoolArray, thresholds: Mapping[str, float] | None) -> dict[str, Statistic]:
    """Every number defined on these rows; a label without a positive row has none."""
    present = [j for j in range(len(LABELS)) if y[:, j].any()]
    complete = len(present) == len(LABELS)
    out: dict[str, Statistic] = {f"pr_auc.{LABELS[j]}": _pr_auc(j) for j in present}
    if complete:
        out["pr_auc_macro"] = _mean([_pr_auc(j) for j in present])
    for target in FPR_TARGETS:
        for j in present:
            out[f"recall_at_fpr_{target * 100:.0f}pct.{LABELS[j]}"] = _recall_at_fpr(j, target)
    if complete:
        out[MACRO_RECALL] = _mean([_recall_at_fpr(j, 0.01) for j in present])
    if thresholds is not None:
        out["recall_at_policy"] = lambda y, scores: float(_fired(scores, thresholds)[y.any(axis=1)].mean())
        out["fpr_at_policy"] = lambda y, scores: float(_fired(scores, thresholds)[~y.any(axis=1)].mean())
    return out


def evaluate(y: BoolArray, scores: FloatArray, thresholds: Mapping[str, float] | None) -> dict[str, Any]:
    """The metrics object of the report schema. thresholds is None for a model they were not fitted to."""
    values = {name: statistic(y, scores) for name, statistic in _statistics(y, thresholds).items()}
    per_label = ("pr_auc", *(f"recall_at_fpr_{target * 100:.0f}pct" for target in FPR_TARGETS))
    metrics: dict[str, Any] = {
        key: {label: values.get(f"{key}.{label}") for label in LABELS} for key in per_label
    }
    for key in ("pr_auc_macro", "recall_at_policy", "fpr_at_policy"):
        metrics[key] = values.get(key)
    return metrics


def _intervals(
    y: BoolArray,
    scores: FloatArray,
    strata: NDArray[np.int64],
    thresholds: Mapping[str, float] | None,
    n_resamples: int,
) -> dict[str, list[float]]:
    """y and scores hold len(strata) messages once per family, one block after another."""
    n = len(strata)
    offsets = np.arange(len(y) // n) * n
    out = {}
    for name, statistic in _statistics(y, thresholds).items():

        def resampled(idx: IndexArray, statistic: Statistic = statistic) -> float:
            rows = (idx[None, :] + offsets[:, None]).ravel()
            return statistic(y[rows], scores[rows])

        low, high = bootstrap_ci(
            resampled, n, n_resamples=n_resamples, seed=BOOTSTRAP_SEED, confidence=CONFIDENCE, strata=strata
        )
        out[name] = [low, high]
    return out


def model_quality(
    model_id: str,
    sample: Sample,
    normalized: Sample,
    score: Scorer,
    thresholds: Mapping[str, float] | None,
    n_resamples: int = N_RESAMPLES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Report rows and their intervals, one for one.

    clean and obfuscated_deobf see the output of cmd/deobf, as the service would send it;
    obfuscated_raw sees the obfuscated text as typed.
    """
    _, strata = np.unique(np.asarray(sample.labels), return_inverse=True)
    y = sample.y
    rows: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []

    def add(condition: str, family: str, scores: FloatArray) -> None:
        repeats = len(scores) // len(y)
        labels = np.tile(y, (repeats, 1))
        key = {"model_id": model_id, "condition": condition, "family": family}
        metrics = evaluate(labels, scores, thresholds)
        rows.append(
            key
            | {
                "n_toxic": int(labels.any(axis=1).sum()),
                "n_normal": int((~labels.any(axis=1)).sum()),
                "metrics": metrics,
            }
        )
        ci = _intervals(labels, scores, strata, thresholds, n_resamples)
        macro = None
        if MACRO_RECALL in ci:
            macro = {
                "value": _statistics(labels, thresholds)[MACRO_RECALL](labels, scores),
                "ci95": ci.pop(MACRO_RECALL),
            }
        intervals.append(key | {"ci95": ci, MACRO_RECALL: macro})
        log.info("%s %s %s done", model_id, condition, family)

    add("clean", ALL, score_in_batches(score, list(normalized.clean)))
    for condition, source in (("obfuscated_raw", sample), ("obfuscated_deobf", normalized)):
        scored = {family: score_in_batches(score, list(source.families[family])) for family in FAMILIES}
        for family in FAMILIES:
            add(condition, family, scored[family])
        add(condition, ALL, np.concatenate([scored[family] for family in FAMILIES]))
    return rows, intervals


def deobfuscator_metrics(
    version: str,
    normalized_clean: Mapping[str, str],
    normalized_families: Mapping[str, Mapping[str, str]],
    raw_normal: Sequence[str],
    normalized_normal: Sequence[str],
) -> dict[str, Any]:
    """restoration_rate over the toxic messages in normalized_clean; clean_change_rate over NORMAL ones."""
    by_family = {
        family: float(np.mean([texts[key] == clean for key, clean in normalized_clean.items()]))
        for family, texts in normalized_families.items()
    }
    changed = [
        normalized != unicodedata.normalize("NFKC", raw).lower()
        for raw, normalized in zip(raw_normal, normalized_normal, strict=True)
    ]
    return {
        "version": version,
        # Every family holds the same messages, so the pooled rate is the mean of the family rates.
        "restoration_rate": float(np.mean(list(by_family.values()))),
        "clean_change_rate": float(np.mean(changed)),
        "n_clean": len(changed),
        "by_family": by_family,
    }
