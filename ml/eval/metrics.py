"""Quality metrics written out as formulas so the unit tests can check them by hand.

Score convention matches policy thresholds: a label is predicted when p >= threshold.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IndexArray = NDArray[np.intp]

# Budgets like 0.29 * 100 evaluate to 28.999999999999996; without the slack floor() loses a negative.
BUDGET_EPS = 1e-9
LOG_LOSS_EPS = 1e-15


@dataclass(frozen=True)
class RecallAtFpr:
    recall: float
    threshold: float
    fpr: float  # achieved on the negatives at `threshold`, never above the target
    n_pos: int
    n_neg: int


def average_precision(y_true: BoolArray, scores: FloatArray) -> float:
    """PR-AUC as step-wise average precision: sum over thresholds of (R_k - R_{k-1}) * P_k.

    Equal scores form one threshold, so the ordering of ties cannot change the value.
    """
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("average_precision: no positive examples")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    sorted_scores = np.asarray(scores, dtype=np.float64)[order]
    tp = np.cumsum(y[order])
    # Last index of every run of equal scores: each run is one threshold.
    last = np.flatnonzero(np.diff(sorted_scores, append=-np.inf) != 0)
    tp_at = tp[last].astype(np.float64)
    precision = tp_at / (last + 1)
    recall = tp_at / n_pos
    recall_step = np.diff(recall, prepend=0.0)
    return float(np.sum(recall_step * precision))


def pr_auc_by_label(y_true: BoolArray, scores: FloatArray, labels: Sequence[str]) -> dict[str, float]:
    """Average precision per label column and their unweighted mean under "macro"."""
    result = {label: average_precision(y_true[:, j], scores[:, j]) for j, label in enumerate(labels)}
    result["macro"] = float(np.mean(list(result.values())))
    return result


def f1_at_threshold(y_true: BoolArray, scores: FloatArray, threshold: float) -> float:
    y = np.asarray(y_true, dtype=bool)
    predicted = np.asarray(scores) >= threshold
    tp = int(np.count_nonzero(predicted & y))
    fp = int(np.count_nonzero(predicted & ~y))
    fn = int(np.count_nonzero(~predicted & y))
    if tp == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def macro_f1(y_true: BoolArray, scores: FloatArray, thresholds: Sequence[float]) -> float:
    return float(np.mean([f1_at_threshold(y_true[:, j], scores[:, j], t) for j, t in enumerate(thresholds)]))


def best_f1_threshold(y_true: BoolArray, scores: FloatArray) -> float:
    """The observed score that maximizes F1 when used as threshold; the highest one wins a tie."""
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("best_f1_threshold: no positive examples")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    sorted_scores = np.asarray(scores, dtype=np.float64)[order]
    tp = np.cumsum(y[order])
    last = np.flatnonzero(np.diff(sorted_scores, append=-np.inf) != 0)
    tp_at = tp[last]
    predicted = last + 1
    f1 = 2 * tp_at / (predicted + n_pos)
    return float(sorted_scores[last[int(np.argmax(f1))]])


def threshold_for_fpr(neg_scores: FloatArray, target_fpr: float) -> float:
    """Smallest threshold t with mean(neg >= t) <= target_fpr.

    With k = floor(target * n) negatives allowed, t sits just above the (k+1)-th highest negative
    score, so tied negatives are admitted or rejected together. The smallest admissible threshold
    also gives the largest recall, since recall only grows as t falls.
    """
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))[::-1]
    if neg.size == 0:
        raise ValueError("threshold_for_fpr: no negative examples")
    allowed = math.floor(target_fpr * neg.size + BUDGET_EPS)
    if allowed >= neg.size:
        return -math.inf
    return float(np.nextafter(neg[allowed], math.inf))


def recall_at_fpr(pos_scores: FloatArray, neg_scores: FloatArray, target_fpr: float) -> RecallAtFpr:
    """Largest recall whose false positive rate on `neg_scores` stays at or below target_fpr."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0:
        raise ValueError("recall_at_fpr: no positive examples")
    threshold = threshold_for_fpr(neg, target_fpr)
    return RecallAtFpr(
        recall=float(np.mean(pos >= threshold)),
        threshold=threshold,
        fpr=float(np.mean(neg >= threshold)),
        n_pos=int(pos.size),
        n_neg=int(neg.size),
    )


def recall_at_fpr_vs_normal(
    y_true: BoolArray, scores: FloatArray, normal: BoolArray, label: int, target_fpr: float
) -> RecallAtFpr:
    """Recall@FPR for one label column with NORMAL rows as the only negatives.

    Rows toxic for another label are neither positives nor negatives here: the question is how many
    clean messages the threshold blocks, not how well labels separate from each other.
    """
    column = scores[:, label]
    return recall_at_fpr(column[y_true[:, label]], column[normal], target_fpr)


def recall_at_fpr_vs_all(y_true: BoolArray, scores: FloatArray, label: int, target_fpr: float) -> RecallAtFpr:
    """Recall@FPR for one label column with every row lacking that label as a negative.

    Unlike recall_at_fpr_vs_normal, messages toxic for another label count as false positives, so
    this also measures how well the labels separate from each other.
    """
    column = scores[:, label]
    return recall_at_fpr(column[y_true[:, label]], column[~y_true[:, label]], target_fpr)


def binary_log_loss(y_true: BoolArray, probs: FloatArray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), LOG_LOSS_EPS, 1 - LOG_LOSS_EPS)
    y = np.asarray(y_true, dtype=bool)
    return float(-np.mean(np.where(y, np.log(p), np.log1p(-p))))


def bootstrap_ci(
    statistic: Callable[[IndexArray], float],
    n: int,
    *,
    n_resamples: int = 1000,
    seed: int = 1337,
    confidence: float = 0.95,
    strata: NDArray[np.int64] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval of statistic(indices) over resamples of range(n).

    With `strata`, each resample draws with replacement inside every stratum and keeps its size,
    so a rare label cannot vanish from a resample and leave the statistic undefined.
    """
    rng = np.random.default_rng(seed)
    if strata is None:
        groups = [np.arange(n)]
    else:
        groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    values = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = np.concatenate([rng.choice(group, size=group.size, replace=True) for group in groups])
        values[i] = statistic(idx)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(low), float(high)
