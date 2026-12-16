"""Parser for the OK.ru Toxic Comments fastText file: `__label__X[,__label__Y] text`."""

from collections.abc import Iterable
from dataclasses import dataclass

NORMAL = "NORMAL"
# Column order of model outputs and of the proto Prediction message.
TOXIC_LABELS = ("OBSCENITY", "INSULT", "THREAT")
EXPECTED_LABELS = frozenset({NORMAL, *TOXIC_LABELS})

LABEL_PREFIX = "__label__"
MAX_EXAMPLES = 10
EXAMPLE_CHARS = 120


class DatasetFormatError(ValueError):
    pass


@dataclass(frozen=True)
class RawRecord:
    line_no: int
    labels: tuple[str, ...]  # sorted by name, as the dataset writes combinations
    text: str


def parse_line(line: str, line_no: int) -> RawRecord:
    """Parses one line; raises DatasetFormatError naming the line on any deviation from the format."""
    head, _, text = line.strip().partition(" ")
    text = text.strip()
    if not head.startswith(LABEL_PREFIX):
        raise DatasetFormatError(f"line {line_no}: no {LABEL_PREFIX} prefix")
    parts = head.split(",")
    if not all(part.startswith(LABEL_PREFIX) for part in parts):
        raise DatasetFormatError(f"line {line_no}: every label needs the {LABEL_PREFIX} prefix")
    names = [part.removeprefix(LABEL_PREFIX) for part in parts]
    unknown = [name for name in names if name not in EXPECTED_LABELS]
    if unknown:
        raise DatasetFormatError(f"line {line_no}: unknown labels {unknown}")
    if len(set(names)) != len(names):
        raise DatasetFormatError(f"line {line_no}: duplicate labels {names}")
    if not text:
        raise DatasetFormatError(f"line {line_no}: empty text")
    if text.startswith(LABEL_PREFIX):
        raise DatasetFormatError(
            f"line {line_no}: labels must be comma separated, found a second label token"
        )
    if NORMAL in names and len(names) > 1:
        raise DatasetFormatError(f"line {line_no}: NORMAL combined with toxic labels {names}")
    return RawRecord(line_no=line_no, labels=tuple(sorted(names)), text=text)


def parse_dataset(lines: Iterable[str]) -> list[RawRecord]:
    """Parses the whole file and fails once with every invalid line counted and the first ones quoted.

    The labels seen must be exactly EXPECTED_LABELS: a missing label means the file is not the
    dataset the model contract describes.
    """
    records: list[RawRecord] = []
    errors: list[str] = []
    for line_no, line in enumerate(lines, start=1):
        try:
            records.append(parse_line(line, line_no))
        except DatasetFormatError as exc:
            errors.append(f"{exc}: {line.rstrip()[:EXAMPLE_CHARS]!r}")
    if errors:
        shown = "\n  ".join(errors[:MAX_EXAMPLES])
        raise DatasetFormatError(f"{len(errors)} invalid line(s); first {MAX_EXAMPLES}:\n  {shown}")
    seen = {label for record in records for label in record.labels}
    if seen != EXPECTED_LABELS:
        raise DatasetFormatError(
            f"label set {sorted(seen)} differs from {sorted(EXPECTED_LABELS)}; "
            f"missing {sorted(EXPECTED_LABELS - seen)}"
        )
    return records
