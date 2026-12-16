from collections import Counter
from collections.abc import Sequence

import numpy as np

from ml.data.dedup import Example

SPLIT_NAMES = ("train", "val", "test")
FRACTIONS = (0.8, 0.1, 0.1)
RARE_TOXIC = "rare_toxic"
MIN_STRATUM = 10


def combination(labels: Sequence[str]) -> str:
    return "+".join(labels)


def stratum_keys(label_sets: Sequence[tuple[str, ...]], min_count: int = MIN_STRATUM) -> list[str]:
    """Label combination per row; combinations seen fewer than min_count times share RARE_TOXIC.

    NORMAL never combines with other labels, so every merged combination is toxic.
    """
    keys = [combination(labels) for labels in label_sets]
    counts = Counter(keys)
    return [key if counts[key] >= min_count else RARE_TOXIC for key in keys]


def stratified_split(
    examples: Sequence[Example], seed: int, min_count: int = MIN_STRATUM
) -> dict[str, list[Example]]:
    """Splits 80/10/10 inside each stratum.

    Examples are ordered by text_sha256 before shuffling, so the assignment depends on the
    deduplicated content and the seed, not on the order of the raw file. Each split is returned
    in raw-file order. Every example must have a distinct text_sha256: one text in two splits
    is a train/test leak.
    """
    hashes = [example.text_sha256 for example in examples]
    if len(set(hashes)) != len(hashes):
        raise ValueError("stratified_split: duplicate text_sha256; deduplicate before splitting")

    ordered = sorted(examples, key=lambda example: example.text_sha256)
    keys = stratum_keys([example.labels for example in ordered], min_count)
    by_stratum: dict[str, list[Example]] = {}
    for key, example in zip(keys, ordered, strict=True):
        by_stratum.setdefault(key, []).append(example)

    rng = np.random.default_rng(seed)
    parts: dict[str, list[Example]] = {name: [] for name in SPLIT_NAMES}
    for key in sorted(by_stratum):
        members = by_stratum[key]
        order = rng.permutation(len(members))
        n_val = round(len(members) * FRACTIONS[1])
        n_test = round(len(members) * FRACTIONS[2])
        n_train = len(members) - n_val - n_test
        bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, None)}
        for name, (start, stop) in bounds.items():
            parts[name].extend(members[i] for i in order[start:stop])
    return {name: sorted(rows, key=lambda example: example.line_no) for name, rows in parts.items()}
