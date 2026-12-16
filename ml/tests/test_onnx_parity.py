"""The exported graph of the trained rubert-tiny2 against its torch weights, on real val texts."""

import numpy as np
import pytest

from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED, load_split
from ml.server.backends import BERT_MODELS_DIR, load_model, newest_model_dir


@pytest.mark.slow
@pytest.mark.local_model
def test_onnx_matches_torch_on_val_texts() -> None:
    from ml.train.export_onnx import PARITY_TOLERANCE

    model_dir = newest_model_dir(BERT_MODELS_DIR)
    texts = load_split(DEFAULT_PROCESSED, "val", DEFAULT_MANIFEST).column("text_norm").to_pylist()[:256]
    assert len(texts) == 256
    exported = load_model(model_dir, backend="onnx").score(texts)
    trained = load_model(model_dir, backend="torch").score(texts)
    assert np.max(np.abs(exported - trained)) <= PARITY_TOLERANCE
