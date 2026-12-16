import random
from collections import Counter

import pytest

from ml.data.dedup import Example, text_sha256
from ml.data.split import RARE_TOXIC, SPLIT_NAMES, stratified_split, stratum_keys


def make_examples(counts: dict[tuple[str, ...], int]) -> list[Example]:
    rows: list[Example] = []
    for labels, count in counts.items():
        for _ in range(count):
            text = f"{'+'.join(labels)} {len(rows)}"
            rows.append(
                Example(
                    line_no=len(rows) + 1,
                    labels=labels,
                    text_raw=text,
                    text_norm=text,
                    text_sha256=text_sha256(text),
                )
            )
    return rows


COUNTS = {
    ("NORMAL",): 1000,
    ("INSULT",): 200,
    ("THREAT",): 50,
    ("INSULT", "THREAT"): 30,
    ("OBSCENITY",): 20,
    ("INSULT", "OBSCENITY"): 9,
    ("OBSCENITY", "THREAT"): 4,
}


def membership(splits: dict[str, list[Example]]) -> dict[str, set[str]]:
    return {name: {r.text_sha256 for r in rows} for name, rows in splits.items()}


def test_split_names() -> None:
    assert SPLIT_NAMES == ("train", "val", "test")


def test_stratum_keys_merge_combinations_below_min_count() -> None:
    label_sets = [("NORMAL",)] * 12 + [("INSULT", "THREAT")] * 10 + [("THREAT",)] * 9 + [("OBSCENITY",)]
    keys = stratum_keys(label_sets, min_count=10)
    assert Counter(keys) == {"NORMAL": 12, "INSULT+THREAT": 10, RARE_TOXIC: 10}


def test_split_is_80_10_10_within_each_stratum() -> None:
    splits = stratified_split(make_examples(COUNTS), seed=1337)
    by_split = {name: Counter("+".join(r.labels) for r in rows) for name, rows in splits.items()}
    assert by_split["train"]["NORMAL"] == 800
    assert by_split["val"]["NORMAL"] == 100
    assert by_split["test"]["NORMAL"] == 100
    assert (by_split["train"]["THREAT"], by_split["val"]["THREAT"], by_split["test"]["THREAT"]) == (40, 5, 5)
    rare = {"INSULT+OBSCENITY", "OBSCENITY+THREAT"}
    rare_counts = [sum(by_split[name][key] for key in rare) for name in SPLIT_NAMES]
    assert sum(rare_counts) == 13
    assert rare_counts[1] >= 1
    assert rare_counts[2] >= 1


def test_split_covers_input_exactly_once() -> None:
    rows = make_examples(COUNTS)
    splits = stratified_split(rows, seed=1337)
    assert sum(len(part) for part in splits.values()) == len(rows)
    sets = membership(splits)
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])


def test_split_is_deterministic_and_ignores_input_order() -> None:
    rows = make_examples(COUNTS)
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    first = stratified_split(rows, seed=1337)
    second = stratified_split(shuffled, seed=1337)
    assert first == stratified_split(rows, seed=1337)
    assert membership(first) == membership(second)


def test_split_depends_on_seed() -> None:
    rows = make_examples(COUNTS)
    assert membership(stratified_split(rows, seed=1337)) != membership(stratified_split(rows, seed=1338))


def test_split_rejects_duplicate_hashes() -> None:
    rows = make_examples({("NORMAL",): 20})
    with pytest.raises(ValueError, match="duplicate"):
        stratified_split([*rows, rows[0]], seed=1337)
