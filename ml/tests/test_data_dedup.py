import hashlib

from ml.data.dedup import DedupStats, Example, dedup, text_sha256


def example(line_no: int, labels: tuple[str, ...], text_norm: str) -> Example:
    return Example(
        line_no=line_no,
        labels=labels,
        text_raw=text_norm.upper(),
        text_norm=text_norm,
        text_sha256=text_sha256(text_norm),
    )


def test_text_sha256_is_hex_digest_of_utf8() -> None:
    assert text_sha256("привет") == hashlib.sha256("привет".encode()).hexdigest()


def test_dedup_keeps_first_of_consistent_group() -> None:
    rows = [
        example(1, ("NORMAL",), "привет"),
        example(2, ("INSULT",), "ты урод"),
        example(3, ("NORMAL",), "привет"),
        example(4, ("NORMAL",), "привет"),
    ]
    kept, stats = dedup(rows)
    assert [r.line_no for r in kept] == [1, 2]
    assert stats == DedupStats(
        input_rows=4,
        duplicates_removed=2,
        conflict_groups=0,
        conflict_rows_removed=0,
        output_rows=2,
    )


def test_dedup_drops_whole_group_with_conflicting_labels() -> None:
    rows = [
        example(1, ("NORMAL",), "спорно"),
        example(2, ("INSULT",), "спорно"),
        example(3, ("NORMAL",), "спорно"),
        example(4, ("INSULT", "THREAT"), "найду"),
        example(5, ("INSULT",), "найду"),
        example(6, ("THREAT",), "чисто"),
    ]
    kept, stats = dedup(rows)
    assert [r.line_no for r in kept] == [6]
    assert stats.conflict_groups == 2
    assert stats.conflict_rows_removed == 5
    assert stats.duplicates_removed == 0
    assert stats.output_rows == 1


def test_dedup_without_duplicates_is_identity() -> None:
    rows = [example(i, ("NORMAL",), f"строка {i}") for i in range(1, 6)]
    kept, stats = dedup(rows)
    assert kept == rows
    assert stats.duplicates_removed == 0
    assert stats.conflict_groups == 0
