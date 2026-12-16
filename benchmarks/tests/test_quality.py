from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from benchmarks.adversarial.perturb import FAMILIES
from benchmarks.profanity import measure_profanity
from benchmarks.quality import LOOKUP_NORMAL_FPR, Sample, deobfuscator_metrics, evaluate, model_quality
from ml.eval.metrics import FloatArray

# Columns: obscenity, insult, threat.
Y = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
SCORES = np.array(
    [
        [0.0, 0.9, 0.0],
        [0.0, 0.0, 0.2],
        [0.8, 0.0, 0.0],
        [0.0, 0.3, 0.0],
        [0.0, 0.6, 0.0],
        [0.0, 0.1, 0.0],
    ]
)
THRESHOLDS = {"obscenity": 0.5, "insult": 0.5, "threat": 0.5}


def test_recall_and_fpr_at_policy_count_any_label_over_its_threshold() -> None:
    metrics = evaluate(Y, SCORES, THRESHOLDS)
    assert metrics["recall_at_policy"] == 0.5
    assert metrics["fpr_at_policy"] == 0.5


def test_a_model_without_calibrated_thresholds_gets_null_policy_metrics() -> None:
    metrics = evaluate(Y, SCORES, None)
    assert metrics["recall_at_policy"] is None
    assert metrics["fpr_at_policy"] is None
    assert metrics["recall_at_fpr_1pct"]["obscenity"] == 1.0
    assert metrics["pr_auc"]["obscenity"] == 1.0
    assert LOOKUP_NORMAL_FPR == (0.01, 0.05)


def test_thresholds_are_compared_in_float32_like_the_service_does() -> None:
    threshold = float(np.float32(0.9999999))
    scores = np.zeros((6, 3))
    scores[:, 1] = threshold - 1e-12
    assert evaluate(Y, scores, {"insult": threshold})["recall_at_policy"] == 1.0


def make_sample(n: int = 12) -> Sample:
    ids = tuple(f"id{i}" for i in range(n))
    labels = tuple("INSULT" if i < n // 2 else "NORMAL" for i in range(n))
    y = np.zeros((n, 3), dtype=bool)
    y[: n // 2, 1] = True
    clean = tuple(f"{'злюка' if i < n // 2 else 'тихий'} {i}" for i in range(n))
    families = {family: tuple(f"{family} {text}" for text in clean) for family in FAMILIES}
    return Sample(ids=ids, labels=labels, y=y, clean=clean, families=families)


def fake_score(texts: Sequence[str]) -> FloatArray:
    scores = np.full((len(texts), 3), 0.01)
    scores[:, 1] = [0.9 if "злюка" in text else 0.02 for text in texts]
    return scores


def test_quality_has_a_row_per_condition_and_family() -> None:
    sample = make_sample()
    rows, intervals = model_quality("m", sample, sample, fake_score, THRESHOLDS, n_resamples=20)
    keys = [(row["condition"], row["family"]) for row in rows]
    assert keys[0] == ("clean", "all")
    for condition in ("obfuscated_raw", "obfuscated_deobf"):
        assert [f for c, f in keys if c == condition] == [*FAMILIES, "all"]
    pooled = next(row for row in rows if row["condition"] == "obfuscated_raw" and row["family"] == "all")
    assert pooled["n_toxic"] == 6 * len(FAMILIES)
    assert pooled["n_normal"] == 6 * len(FAMILIES)
    assert [(i["condition"], i["family"]) for i in intervals] == keys
    low, high = intervals[0]["ci95"]["recall_at_policy"]
    assert (low, high) == (1.0, 1.0)
    assert intervals[0]["recall_at_fpr_1pct_macro"] is None


def test_deobfuscator_rates_compare_normalized_texts() -> None:
    clean = {"a": "угроза", "b": "брань"}
    normalized_families = {"repeats": {"a": "угроза", "b": "брааань"}, "masks": {"a": "угроза", "b": "брань"}}
    result = deobfuscator_metrics(
        "deobf/1", clean, normalized_families, raw_normal=["Ясно", "ЖЖЖ"], normalized_normal=["ясно", "ж"]
    )
    assert result == {
        "version": "deobf/1",
        "restoration_rate": 0.75,
        "clean_change_rate": 0.5,
        "n_clean": 2,
        "by_family": {"repeats": 0.5, "masks": 1.0},
    }


def test_profanity_is_counted_with_and_without_the_normalizer(deobf_binary: Path, tmp_path: Path) -> None:
    corpus = tmp_path / "clean_words.txt"
    corpus.write_text("\n".join(["# comment", "мандарин", "колебаться"]), encoding="utf-8")
    texts = {"a": "какая же это блядская погода", "b": "сегодня хорошая погода"}
    section, detail = measure_profanity(deobf_binary, texts, [corpus], seed=1337)
    assert section["n_reference"] == 1
    assert section["n_clean_corpus"] == 2
    assert section["false_positive_rate_clean"] == 0.0
    assert set(section["by_family"]) == set(FAMILIES)
    assert section["by_family"]["zero_width"]["deobf"] == 1.0
    assert detail["by_family"]["zero_width"]["n"] == 1
    assert 0.0 <= section["detected_obfuscated_raw"] <= section["detected_obfuscated_deobf"] <= 1.0


def test_profanity_needs_a_reference_set(deobf_binary: Path, tmp_path: Path) -> None:
    corpus = tmp_path / "clean.txt"
    corpus.write_text("привет\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        measure_profanity(deobf_binary, {"a": "добрый день"}, [corpus], seed=1337)
