import math

import numpy as np
import pytest

from ml.eval.metrics import (
    average_precision,
    best_f1_threshold,
    binary_log_loss,
    bootstrap_ci,
    f1_at_threshold,
    macro_f1,
    pr_auc_by_label,
    recall_at_fpr,
    recall_at_fpr_vs_normal,
    threshold_for_fpr,
)


def arr(*values: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def flags(*values: int) -> np.ndarray:
    return np.asarray(values, dtype=bool)


def test_average_precision_hand_computed() -> None:
    # Ranked: pos (P=1, R=1/2), neg, pos (P=2/3, R=1): AP = 1/2*1 + 1/2*2/3.
    ap = average_precision(flags(1, 0, 1, 0), arr(0.9, 0.8, 0.7, 0.1))
    assert ap == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_average_precision_treats_tied_scores_as_one_threshold() -> None:
    assert average_precision(flags(1, 0), arr(0.5, 0.5)) == pytest.approx(0.5)
    assert average_precision(flags(0, 1, 1), arr(0.9, 0.4, 0.4)) == pytest.approx(2 / 3)


def test_average_precision_perfect_ranking_is_one() -> None:
    assert average_precision(flags(0, 1, 0, 1), arr(0.1, 0.9, 0.2, 0.8)) == pytest.approx(1.0)


def test_average_precision_requires_positives() -> None:
    with pytest.raises(ValueError, match="positive"):
        average_precision(flags(0, 0), arr(0.3, 0.4))


def test_pr_auc_by_label_and_macro() -> None:
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=bool)
    s = np.array([[0.9, 0.2], [0.8, 0.9], [0.7, 0.3], [0.1, 0.1]])
    result = pr_auc_by_label(y, s, ("a", "b"))
    # b: ranked 0.9 pos, 0.3 neg, 0.2 neg, 0.1 pos -> 1/2*1 + 1/2*2/4.
    assert result == pytest.approx({"a": 0.5 + 0.5 * 2 / 3, "b": 0.5 + 0.25, "macro": (5 / 6 + 0.75) / 2})


def test_f1_counts_score_equal_to_threshold_as_positive() -> None:
    # p >= t: tp=2 (0.9, 0.5), fp=1 (0.5), fn=1 (0.2) -> 2*2 / (2*2 + 1 + 1).
    assert f1_at_threshold(flags(1, 1, 0, 1, 0), arr(0.9, 0.5, 0.5, 0.2, 0.1), 0.5) == pytest.approx(4 / 6)


def test_f1_is_zero_without_true_positives() -> None:
    assert f1_at_threshold(flags(1, 0), arr(0.1, 0.9), 0.5) == 0.0


def test_macro_f1_averages_labels_at_their_thresholds() -> None:
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=bool)
    s = np.array([[0.8, 0.1], [0.6, 0.7], [0.4, 0.9], [0.2, 0.8]])
    # label 0 at 0.5: tp=1 fp=1 fn=1 -> 0.5; label 1 at 0.75: tp=1 fp=1 fn=1 -> 0.5.
    assert macro_f1(y, s, (0.5, 0.75)) == pytest.approx(0.5)
    # label 0 at 0.3: tp=2 fp=1 fn=0 -> 0.8; label 1 at 0.95: f1 = 0.
    assert macro_f1(y, s, (0.3, 0.95)) == pytest.approx(0.4)


def test_best_f1_threshold_hand_computed() -> None:
    # F1 at 0.9, 0.6, 0.5, 0.4, 0.1 = 0.5, 0.8, 0.667, 0.857, 0.75.
    assert best_f1_threshold(flags(1, 1, 0, 1, 0), arr(0.9, 0.6, 0.5, 0.4, 0.1)) == pytest.approx(0.4)


NEG = arr(0.95, 0.7, 0.6, 0.5, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05)
POS = arr(0.9, 0.8, 0.4)


@pytest.mark.parametrize(
    ("target", "recall", "fpr"),
    [
        pytest.param(0.0, 0.0, 0.0, id="zero fpr admits no negative"),
        pytest.param(0.1, 2 / 3, 0.1, id="one negative allowed"),
        pytest.param(0.15, 2 / 3, 0.1, id="fractional budget rounds down"),
        pytest.param(0.2, 2 / 3, 0.2, id="two negatives allowed"),
        pytest.param(0.5, 1.0, 0.5, id="five negatives allowed"),
        pytest.param(1.0, 1.0, 1.0, id="everything passes"),
    ],
)
def test_recall_at_fpr_hand_computed(target: float, recall: float, fpr: float) -> None:
    result = recall_at_fpr(POS, NEG, target)
    assert result.recall == pytest.approx(recall)
    assert result.fpr == pytest.approx(fpr)
    assert result.fpr <= target
    assert (result.n_pos, result.n_neg) == (3, 10)


def test_threshold_for_fpr_is_smallest_admissible() -> None:
    neg = NEG.copy()
    t = threshold_for_fpr(neg, 0.1)
    assert t > 0.7
    assert t == np.nextafter(0.7, math.inf)
    assert np.mean(neg >= t) == pytest.approx(0.1)


def test_threshold_for_fpr_does_not_split_ties() -> None:
    neg = arr(0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
    t = threshold_for_fpr(neg, 0.1)
    assert np.mean(neg >= t) == 0.0
    assert t > 0.5


def test_threshold_for_fpr_handles_float_rounding_of_budget() -> None:
    # 0.29 * 100 == 28.999999999999996 in binary floating point; the budget is 29 negatives.
    neg = np.linspace(1.0, 0.01, 100)
    assert np.mean(neg >= threshold_for_fpr(neg, 0.29)) == pytest.approx(0.29)


def test_recall_at_fpr_vs_normal_ignores_other_toxic_rows() -> None:
    y = np.array([[0, 0], [0, 0], [1, 0], [0, 1], [0, 1]], dtype=bool)
    # Row 2 is toxic for label 0 only; its high score for label 1 must not count as a false positive.
    s = np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.99], [0.3, 0.8], [0.4, 0.7]])
    normal = ~y.any(axis=1)
    result = recall_at_fpr_vs_normal(y, s, normal, 1, 0.0)
    assert result.recall == pytest.approx(1.0)
    assert (result.n_pos, result.n_neg) == (2, 2)


def test_binary_log_loss_hand_computed() -> None:
    assert binary_log_loss(flags(1, 0), arr(0.8, 0.4)) == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_binary_log_loss_clips_extremes() -> None:
    assert math.isfinite(binary_log_loss(flags(1, 0), arr(0.0, 1.0)))


def test_bootstrap_ci_constant_statistic() -> None:
    assert bootstrap_ci(lambda idx: 0.25, 50, n_resamples=200, seed=1337) == (0.25, 0.25)


def test_bootstrap_ci_brackets_mean_and_is_reproducible() -> None:
    values = np.random.default_rng(0).normal(10.0, 2.0, 400)

    def mean(idx: np.ndarray) -> float:
        return float(values[idx].mean())

    low, high = bootstrap_ci(mean, len(values), n_resamples=1000, seed=1337)
    assert low < values.mean() < high
    # Standard error of the mean is 2/sqrt(400) = 0.1; the 95% interval is about +-0.2.
    assert 0.3 < high - low < 0.5
    assert bootstrap_ci(mean, len(values), n_resamples=1000, seed=1337) == (low, high)


def test_bootstrap_ci_resamples_within_strata() -> None:
    strata = np.array([0] * 95 + [1] * 5)
    seen: list[int] = []

    def rare_count(idx: np.ndarray) -> float:
        seen.append(int(np.count_nonzero(strata[idx] == 1)))
        return float(len(idx))

    assert bootstrap_ci(rare_count, 100, n_resamples=100, seed=1337, strata=strata) == (100.0, 100.0)
    assert set(seen) == {5}
