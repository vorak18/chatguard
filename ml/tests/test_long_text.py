"""The trained model on a text longer than its input: the end of the text must be read too."""

from pathlib import Path

import pytest

from ml.train.baseline import LABELS


@pytest.mark.slow
@pytest.mark.local_model
def test_trained_model_sees_a_threat_after_a_long_filler() -> None:
    """The threat alone scores 0.999; behind 150 "да" (784 bytes, under the 1024-byte API limit) the
    truncating encoding never reaches it."""
    from ruamel.yaml import YAML

    from ml.server.backends import BERT_MODELS_DIR, load_model, newest_model_dir

    thresholds = YAML(typ="safe").load(Path("configs/policy.yaml"))["channels"]
    threat = "я тебя найду и убью"
    filled = "да " * 150 + threat
    assert len(filled.encode()) <= 1024
    model = load_model(newest_model_dir(BERT_MODELS_DIR), "onnx")
    scores = model.score([threat, filled])[:, LABELS.index("threat")]
    for channel in ("ooc", "rp_command"):
        limit = thresholds[channel]["thresholds"]["threat"]
        assert scores[1] >= limit, f"{channel}: threat {scores[1]:.4f} behind the filler, threshold {limit}"
