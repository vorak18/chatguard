"""Tokenization shared by training, export and serving, so all three feed the model the same ids."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


def encode(tokenizer: Any, texts: Sequence[str], max_length: int) -> dict[str, NDArray[np.int64]]:
    """Pads to the longest text of the batch and truncates at max_length tokens, specials included."""
    batch = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_token_type_ids=True,
        return_tensors="np",
    )
    return {name: np.asarray(batch[name], dtype=np.int64) for name in INPUT_NAMES}
