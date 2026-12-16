"""`make calibrate`: policy thresholds from the NORMAL rows of the val split.

For every threshold set of configs/policy.yaml and every label it names, the threshold is the lowest
one whose false positive rate on NORMAL val messages stays within calibration.targets.
"""

import argparse
import io
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.scalarfloat import ScalarFloat

from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED, load_split, read_manifest, split_sha256
from ml.eval.metrics import FloatArray, threshold_for_fpr
from ml.server.backends import (
    BERT_MODELS_DIR,
    LoadedModel,
    load_model,
    newest_model_dir,
    score_in_batches,
)
from ml.train.baseline import LABELS, label_matrix

log = logging.getLogger(__name__)

DEFAULT_POLICY = Path("configs/policy.yaml")


# ruamel writes flow mappings as {a: 1}; the policy file spells them { a: 1 }.
FLOW_MAPPING = re.compile(r"\{\s*([^{}#\n]+?)\s*\}")


class CalibrationError(ValueError):
    pass


def lowest_threshold(negatives: FloatArray, target_fpr: float) -> float:
    """The lowest float32 threshold with mean(negatives >= t) <= target_fpr, both seen as float32.

    The service compares float32 scores with float32 thresholds. A threshold found in float64 sits
    one float64 step above a negative score and would collapse onto it in float32.
    """
    served = np.asarray(negatives, dtype=np.float32).astype(np.float64)
    just_above = threshold_for_fpr(served, target_fpr)
    if not np.isfinite(just_above):
        raise CalibrationError(f"target FPR {target_fpr} admits every negative: there is no threshold")
    highest_rejected = np.float32(np.nextafter(just_above, -np.inf))
    threshold = np.nextafter(highest_rejected, np.float32(np.inf))
    if not 0 < threshold < 1:
        raise CalibrationError(f"threshold {threshold!r} for FPR {target_fpr} is outside (0, 1)")
    return float(threshold)


def _sections(policy: Any) -> dict[str, Any]:
    channels = policy["channels"]
    return {
        "rp_command": channels["rp_command"],
        "ooc": channels["ooc"],
        "ic": channels["ic"],
        "escalation": policy["escalation"],
    }


def _short_float32(value: float) -> ScalarFloat:
    """The shortest decimal that reads back as the same float32."""
    text = np.format_float_positional(np.float32(value), unique=True)
    scalar: ScalarFloat = ScalarFloat(float(text), width=len(text), prec=text.index("."))
    return scalar


def calibrate(
    model_dir: Path,
    processed_dir: Path,
    data_manifest_path: Path,
    policy_path: Path,
    load: Callable[[Path], LoadedModel] = load_model,
) -> dict[str, dict[str, float]]:
    """Rewrites the thresholds and the calibration block of policy_path, keeping its comments.

    Returns the thresholds by section. Nothing is written when any of them is unusable or when
    rp_command would be laxer than ooc.
    """
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    policy = yaml.load(policy_path.read_text(encoding="utf-8"))
    targets = {name: float(entry["fpr"]) for name, entry in policy["calibration"]["targets"].items()}

    model = load(model_dir)
    data_manifest = read_manifest(data_manifest_path)
    val = load_split(processed_dir, "val", data_manifest_path)
    normal = ~label_matrix(val).any(axis=1)
    texts = [text for text, keep in zip(val.column("text_norm").to_pylist(), normal, strict=True) if keep]
    scores = score_in_batches(model.score, texts)
    log.info("scored %d NORMAL val messages with %s (%s)", len(texts), model.model_id, model.backend)

    thresholds: dict[str, dict[str, float]] = {}
    sections = _sections(policy)
    for name, section in sections.items():
        thresholds[name] = {}
        for label in section["thresholds"]:
            column = scores[:, LABELS.index(label)]
            value = lowest_threshold(column, targets[name])
            thresholds[name][label] = float(_short_float32(value))
            achieved = float(np.mean(column.astype(np.float32) >= np.float32(value)))
            log.info(
                "%s %s: threshold %.6f, FPR %.5f of target %g", name, label, value, achieved, targets[name]
            )

    for label, strict in thresholds["rp_command"].items():
        lax = thresholds["ooc"][label]
        if strict > lax:
            raise CalibrationError(
                f"rp_command {label} threshold {strict} is above the ooc one {lax}: "
                "rp_command must not be laxer than ooc; check calibration.targets"
            )

    for name, section in sections.items():
        for label, value in thresholds[name].items():
            section["thresholds"][label] = _short_float32(value)
    val_sha256 = split_sha256(data_manifest, "val")
    calibration = policy["calibration"]
    calibration["source"] = f"val:{val_sha256}"
    calibration["model_id"] = model.model_id
    calibration["val_split_sha256"] = val_sha256

    buffer = io.StringIO()
    yaml.dump(policy, buffer)
    text = FLOW_MAPPING.sub(r"{ \1 }", buffer.getvalue())
    policy_path.write_text(text, encoding="utf-8", newline="\n")
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.eval.calibrate", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help=f"default: newest run under {BERT_MODELS_DIR}")
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = args.model_dir or newest_model_dir(BERT_MODELS_DIR)
    calibrate(model_dir, args.processed, args.data_manifest, args.policy)


if __name__ == "__main__":
    main()
