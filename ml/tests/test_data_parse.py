import pytest

from ml.data.parse import DatasetFormatError, RawRecord, parse_dataset, parse_line

ALL_LABELS_LINES = [
    "__label__NORMAL обычное сообщение",
    "__label__INSULT ты урод",
    "__label__THREAT я тебя найду",
    "__label__OBSCENITY текст про насилие",
]


def test_parse_line_single_label() -> None:
    assert parse_line("__label__NORMAL когда мы статус получили?", 7) == RawRecord(
        line_no=7, labels=("NORMAL",), text="когда мы статус получили?"
    )


def test_parse_line_orders_multi_labels_canonically() -> None:
    record = parse_line("__label__THREAT,__label__INSULT заколоть урода", 1)
    assert record.labels == ("INSULT", "THREAT")
    assert record.text == "заколоть урода"


def test_parse_line_strips_surrounding_whitespace_and_newline() -> None:
    assert parse_line("__label__INSULT  скотина! что сказать \n", 3).text == "скотина! что сказать"


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("", id="empty line"),
        pytest.param("обычный текст без метки", id="no label prefix"),
        pytest.param("__label__NORMAL", id="label without text"),
        pytest.param("__label__NORMAL    ", id="label with blank text"),
        pytest.param("__label__ текст", id="empty label name"),
        pytest.param("__label__normal текст", id="lower case label"),
        pytest.param("__label__TOXIC текст", id="unknown label"),
        pytest.param("__label__INSULT,__label__INSULT текст", id="duplicate label"),
        pytest.param("__label__INSULT, текст", id="trailing comma"),
        pytest.param("__label__INSULT __label__THREAT текст", id="space separated second label"),
        pytest.param("__label__INSULT,THREAT текст", id="label without prefix after comma"),
    ],
)
def test_parse_line_rejects_malformed(line: str) -> None:
    with pytest.raises(DatasetFormatError):
        parse_line(line, 1)


def test_parse_dataset_accepts_exact_label_set() -> None:
    records = parse_dataset([*ALL_LABELS_LINES, "__label__INSULT,__label__THREAT урод, найду"])
    assert [r.line_no for r in records] == [1, 2, 3, 4, 5]
    assert records[4].labels == ("INSULT", "THREAT")


def test_parse_dataset_rejects_normal_with_toxic_and_shows_lines() -> None:
    lines = [*ALL_LABELS_LINES, "__label__NORMAL,__label__INSULT спорная строка"]
    with pytest.raises(DatasetFormatError) as excinfo:
        parse_dataset(lines)
    message = str(excinfo.value)
    assert "NORMAL" in message
    assert "line 5" in message
    assert "спорная строка" in message


def test_parse_dataset_reports_every_bad_line_count_and_examples() -> None:
    bad = ["мусор", "__label__TOXIC текст", "__label__NORMAL,__label__THREAT текст"]
    with pytest.raises(DatasetFormatError) as excinfo:
        parse_dataset([*ALL_LABELS_LINES, *bad])
    message = str(excinfo.value)
    assert "3 invalid line" in message
    for line_no in (5, 6, 7):
        assert f"line {line_no}" in message


def test_parse_dataset_requires_every_expected_label() -> None:
    lines = [line for line in ALL_LABELS_LINES if "THREAT" not in line]
    with pytest.raises(DatasetFormatError, match="THREAT"):
        parse_dataset(lines)
