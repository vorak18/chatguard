"""A text longer than the model's input is scored over windows of it, so its end counts as its start does."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.encoding import INPUT_NAMES, encode, encode_windows
from ml.eval.metrics import FloatArray
from ml.server.backends import window_max_scorer
from ml.train.baseline import LABELS

THREAT = LABELS.index("threat")
MAX_LENGTH = 16  # 14 tokens of text per window, the stride is 16 // 4 = 4 tokens


def tiny_tokenizer(directory: Path) -> Any:
    from transformers import BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "да", "тебя", "убью"]
    vocab_file = directory / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8", newline="\n")
    return BertTokenizerFast(str(vocab_file), do_lower_case=False)


def bigram_model(tokenizer: Any) -> Callable[[dict[str, Any]], FloatArray]:
    """threat = 1 for a window holding "тебя убью" in a row: a phrase counts only when seen whole."""
    first, second = tokenizer.convert_tokens_to_ids(["тебя", "убью"])

    def forward(inputs: dict[str, Any]) -> FloatArray:
        ids = inputs["input_ids"]
        hit = ((ids[:, :-1] == first) & (ids[:, 1:] == second)).any(axis=1)
        scores = np.zeros((len(ids), len(LABELS)))
        scores[:, THREAT] = hit
        return scores

    return forward


def test_short_texts_get_one_window_equal_to_the_truncating_encoding(tmp_path: Path) -> None:
    tokenizer = tiny_tokenizer(tmp_path)
    texts = ["да тебя убью", "да", ""]
    inputs, owners = encode_windows(tokenizer, texts, MAX_LENGTH, MAX_LENGTH // 4)
    plain = encode(tokenizer, texts, MAX_LENGTH)
    assert owners.tolist() == [0, 1, 2]
    for name in INPUT_NAMES:
        np.testing.assert_array_equal(inputs[name], plain[name])


@pytest.mark.parametrize(
    ("filler", "where"),
    [
        (40, "far past the first window"),
        (13, "split by the first window boundary: тебя is its last token"),
        (0, "inside the first window"),
    ],
)
def test_phrase_anywhere_in_a_long_text_is_scored(tmp_path: Path, filler: int, where: str) -> None:
    tokenizer = tiny_tokenizer(tmp_path)
    score = window_max_scorer(bigram_model(tokenizer), tokenizer, MAX_LENGTH)
    texts = ["да " * filler + "тебя убью", "да " * 60, "убью тебя"]
    assert score(texts)[:, THREAT].tolist() == [1.0, 0.0, 0.0], where


def test_windows_of_many_texts_go_back_to_their_own_text(tmp_path: Path) -> None:
    tokenizer = tiny_tokenizer(tmp_path)
    score = window_max_scorer(bigram_model(tokenizer), tokenizer, MAX_LENGTH, windows_per_pass=3)
    texts = ["да " * 30, "да " * 30 + "тебя убью", "да", "тебя убью " + "да " * 30, "да " * 50]
    assert score(texts)[:, THREAT].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]
