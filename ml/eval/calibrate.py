"""`make calibrate`: policy thresholds from the val split.

A channel fires when any of its labels reaches its threshold, so calibration.targets bound the share of
val negatives on which a threshold set of configs/policy.yaml fires as a whole. Negatives are NORMAL
rows; for ic they also include rows labelled INSULT only, since insults are allowed there.

The labels of a set share one per-label rate f, the largest that keeps the set within its target, and
each threshold is the lowest one that admits at most f of the negatives. ml/reports/calibration.json
records what the thresholds do on val and test; test takes no part in choosing them.
"""

import argparse
import io
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.scalarfloat import ScalarFloat

from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED, load_split, read_manifest, split_sha256
from ml.eval.metrics import BoolArray, FloatArray, threshold_for_fpr
from ml.runinfo import git_commit, git_dirty, utc_now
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
DEFAULT_REPORT = Path("ml/reports/calibration.json")
REPORT_VERSION = 1
# A channel not listed here is calibrated against NORMAL rows alone.
INSULT_IS_NEGATIVE = frozenset({"ic"})


# ruamel writes flow mappings as {a: 1}; the policy file spells them { a: 1 }.
FLOW_MAPPING = re.compile(r"\{\s*([^{}#\n]+?)\s*\}")


class CalibrationError(ValueError):
    pass


def _threshold_above(negatives: FloatArray, target_fpr: float) -> np.float32:
    """The lowest float32 threshold with mean(negatives >= t) <= target_fpr, both seen as float32.

    The service compares float32 scores with float32 thresholds. A threshold found in float64 sits
    one float64 step above a negative score and would collapse onto it in float32.
    """
    served = np.asarray(negatives, dtype=np.float32).astype(np.float64)
    just_above = threshold_for_fpr(served, target_fpr)
    if not np.isfinite(just_above):
        raise CalibrationError(f"target FPR {target_fpr} admits every negative: there is no threshold")
    highest_rejected = np.float32(np.nextafter(just_above, -np.inf))
    return np.float32(np.nextafter(highest_rejected, np.float32(np.inf)))


def lowest_threshold(negatives: FloatArray, target_fpr: float) -> float:
    """_threshold_above, refused unless the policy can use it: thresholds live in (0, 1)."""
    threshold = _threshold_above(negatives, target_fpr)
    if not 0 < threshold < 1:
        raise CalibrationError(f"threshold {threshold!r} for FPR {target_fpr} is outside (0, 1)")
    return float(threshold)


def channel_thresholds(negatives: FloatArray, target: float) -> tuple[float, list[float]]:
    """The shared per-label rate f and the thresholds, in column order, of one threshold set.

    `negatives` holds one column per label of the set. The share of rows reaching any threshold only
    grows with f, and thresholds only change where f * n crosses an integer, so f is found by
    bisecting over the number of negatives each label may admit.
    """
    n = len(negatives)
    served = np.asarray(negatives, dtype=np.float32)

    def fired(allowed: int) -> float:
        thresholds = np.array([_threshold_above(column, allowed / n) for column in served.T])
        return float(np.mean((served >= thresholds).any(axis=1)))

    # Admitting no negative fires on none of them, so `low` always satisfies the target.
    low, high = 0, n - 1
    while low < high:
        middle = (low + high + 1) // 2
        if fired(middle) <= target:
            low = middle
        else:
            high = middle - 1
    rate = low / n
    return rate, [lowest_threshold(column, rate) for column in served.T]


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


def _insult_only(y: BoolArray) -> BoolArray:
    insult = LABELS.index("insult")
    return np.asarray(y[:, insult] & (y.sum(axis=1) == 1), dtype=bool)


def _negative_rows(y: BoolArray, section: str) -> BoolArray:
    normal = ~y.any(axis=1)
    return normal | _insult_only(y) if section in INSULT_IS_NEGATIVE else normal


def _measure(scores: FloatArray, y: BoolArray, section: str, thresholds: dict[str, float]) -> dict[str, Any]:
    """Share of each kind of row on which the threshold set fires, as the service would compare them."""
    columns = [LABELS.index(label) for label in thresholds]
    limits = np.array(list(thresholds.values()), dtype=np.float32)
    fired = (scores[:, columns].astype(np.float32) >= limits).any(axis=1)
    subsets = {
        "negatives": _negative_rows(y, section),
        "normal": ~y.any(axis=1),
        "insult_only": _insult_only(y),
        "toxic": y.any(axis=1),
        "threat_or_obscenity": y[:, LABELS.index("threat")] | y[:, LABELS.index("obscenity")],
    }
    return {
        name: {"share": float(fired[rows].mean()), "n": int(rows.sum())} for name, rows in subsets.items()
    }


def calibrate(
    model_dir: Path,
    processed_dir: Path,
    data_manifest_path: Path,
    policy_path: Path,
    report_path: Path,
    load: Callable[[Path], LoadedModel] = load_model,
) -> dict[str, dict[str, float]]:
    """Rewrites the thresholds and the calibration block of policy_path, keeping its comments.

    Returns the thresholds by section and writes their effect on val and test to report_path. Nothing
    is written when any threshold is unusable or when rp_command would be laxer than ooc.
    """
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    policy = yaml.load(policy_path.read_text(encoding="utf-8"))
    targets = {name: float(entry["fpr"]) for name, entry in policy["calibration"]["targets"].items()}
    commit, dirty = git_commit(), git_dirty()

    model = load(model_dir)
    data_manifest = read_manifest(data_manifest_path)

    def scored(split: str) -> tuple[FloatArray, BoolArray]:
        table = load_split(processed_dir, split, data_manifest_path)
        scores = score_in_batches(model.score, table.column("text_norm").to_pylist())
        log.info("scored %d %s messages with %s (%s)", len(scores), split, model.model_id, model.backend)
        return scores, label_matrix(table)

    val_scores, val_y = scored("val")
    thresholds: dict[str, dict[str, float]] = {}
    rates: dict[str, float] = {}
    sections = _sections(policy)
    for name, section in sections.items():
        labels = list(section["thresholds"])
        columns = [LABELS.index(label) for label in labels]
        negatives = val_scores[_negative_rows(val_y, name)][:, columns]
        rates[name], values = channel_thresholds(negatives, targets[name])
        thresholds[name] = {
            label: float(_short_float32(value)) for label, value in zip(labels, values, strict=True)
        }
        log.info("%s: per-label rate %.6f, thresholds %s", name, rates[name], thresholds[name])

    for label, strict in thresholds["rp_command"].items():
        lax = thresholds["ooc"][label]
        if strict > lax:
            raise CalibrationError(
                f"rp_command {label} threshold {strict} is above the ooc one {lax}: "
                "rp_command must not be laxer than ooc; check calibration.targets"
            )

    test_scores, test_y = scored("test")
    channels: dict[str, dict[str, Any]] = {
        name: {
            "target": targets[name],
            "f": rates[name],
            "thresholds": thresholds[name],
            "val": _measure(val_scores, val_y, name, thresholds[name]),
            "test": _measure(test_scores, test_y, name, thresholds[name]),
        }
        for name in sections
    }
    for name, channel in channels.items():
        log.info(
            "%s: fires on %.5f of val negatives (target %g), %.5f of test negatives",
            name,
            channel["val"]["negatives"]["share"],
            channel["target"],
            channel["test"]["negatives"]["share"],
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

    report = {
        "report_version": REPORT_VERSION,
        "model_id": model.model_id,
        "backend": model.backend,
        "generated_at": utc_now(),
        "git_commit": commit,
        "git_dirty": dirty,
        "data": {
            "normalizer_version": model.normalizer_version,
            "val_sha256": val_sha256,
            "test_sha256": split_sha256(data_manifest, "test"),
        },
        "thresholds_source": "val",
        "share_definition": (
            "share of the rows on which any label of the channel reaches its threshold; negatives are "
            "NORMAL rows, for ic also rows labelled INSULT only"
        ),
        "channels": channels,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("report written to %s", report_path)
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.eval.calibrate", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help=f"default: newest run under {BERT_MODELS_DIR}")
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = args.model_dir or newest_model_dir(BERT_MODELS_DIR)
    calibrate(model_dir, args.processed, args.data_manifest, args.policy, args.report)


if __name__ == "__main__":
    main()
