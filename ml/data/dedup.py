import hashlib
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    line_no: int  # 1-based line in the raw file
    labels: tuple[str, ...]
    text_raw: str
    text_norm: str
    text_sha256: str


@dataclass(frozen=True)
class DedupStats:
    input_rows: int
    duplicates_removed: int  # extra copies dropped from groups whose labels agree
    conflict_groups: int  # groups dropped whole because copies disagree on labels
    conflict_rows_removed: int
    output_rows: int


def text_sha256(text_norm: str) -> str:
    return hashlib.sha256(text_norm.encode("utf-8")).hexdigest()


def dedup(examples: Sequence[Example]) -> tuple[list[Example], DedupStats]:
    """Keeps the first example of each sha256(text_norm) group, in input order.

    A group whose copies carry different label sets has no trustworthy label, so all of it goes.
    """
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(example.text_sha256, []).append(example)

    kept: list[Example] = []
    duplicates = conflict_groups = conflict_rows = 0
    for group in groups.values():
        if len({example.labels for example in group}) > 1:
            conflict_groups += 1
            conflict_rows += len(group)
            continue
        kept.append(group[0])
        duplicates += len(group) - 1
    return kept, DedupStats(
        input_rows=len(examples),
        duplicates_removed=duplicates,
        conflict_groups=conflict_groups,
        conflict_rows_removed=conflict_rows,
        output_rows=len(kept),
    )
