"""`make bench-quality`: model quality, de-obfuscator rates and lexicon robustness on the test split."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks import servers
from benchmarks.adversarial.generate import (
    DEFAULT_GOLDEN,
    DEFAULT_OUT,
    NORMAL,
    SEED,
    generate,
    manifest_sha256,
)
from benchmarks.adversarial.perturb import FAMILIES
from benchmarks.deobf import DEFAULT_BINARY, normalize
from benchmarks.profanity import measure_profanity
from benchmarks.quality import (
    BOOTSTRAP_SEED,
    CONFIDENCE,
    N_RESAMPLES,
    Sample,
    deobfuscator_metrics,
    load_sample,
    model_quality,
    normalized_sample,
)
from benchmarks.report import (
    PARTS,
    PROFILE,
    RESULTS,
    Policy,
    RefusalError,
    ensure_clean,
    environment,
    publish,
    read_policy,
)
from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED, load_split, read_manifest, split_sha256
from ml.data.normalize import deobf_version
from ml.eval.baseline_report import parameter_count
from ml.server.backends import BERT_MODELS_DIR, newest_model_dir
from ml.train.baseline import MANIFEST_FILE

log = logging.getLogger("benchmarks.quality")

BASELINE_MODELS_DIR = Path("var/models/baseline")
POLICY_PATH = Path("configs/policy.yaml")
LEXICON_CORPORA = Path("internal/profanity/testdata/golden")
SOURCE = "OK.ru Toxic Comments, test split"


def dataset_section(golden: Path, data_manifest: Path) -> dict[str, Any]:
    manifest = json.loads(golden.read_text(encoding="utf-8"))
    return {
        "source": SOURCE,
        "test_split_sha256": split_sha256(read_manifest(data_manifest), "test"),
        "adversarial_manifest_sha256": manifest_sha256(golden),
        "seed": manifest["seed"],
        "n_toxic": manifest["n_toxic"],
        "n_normal": manifest["n_normal"],
    }


def policy_section(policy: Policy) -> dict[str, Any]:
    return {
        "policy_version": policy.version,
        "calibration_source": policy.calibration_source,
        "profile": PROFILE,
    }


def model_section(model_dir: Path) -> dict[str, Any]:
    manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    return {
        "model_id": manifest["model_id"],
        "family": manifest["family"],
        "normalizer_version": manifest["normalizer_version"],
        "params": parameter_count(manifest),
    }


def score_model(
    model_dir: Path,
    backend: str,
    version: str,
    policy: Policy,
    sample: Sample,
    normalized: Sample,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # Math fonts take four bytes a letter; the obfuscated text is sent as typed, so the server's
    # default text limit must not apply.
    args = ("--backend", backend, "--max-text-bytes", "65536")
    with servers.ml_server(model_dir, *args, log_name=f"ml-{backend}-quality.log") as address:
        info = servers.model_info(address)
        if info.normalizer_version != version:
            raise RefusalError(
                f"{info.model_id} was trained on {info.normalizer_version}, var/bin/deobf is {version}"
            )
        thresholds = policy.thresholds if info.model_id == policy.calibration_model_id else None
        if thresholds is None:
            log.info("%s: thresholds were fitted to another model, policy metrics are null", info.model_id)
        with servers.scorer(address) as score:
            return model_quality(info.model_id, sample, normalized, score, thresholds)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.bench_quality", description=__doc__)
    parser.add_argument("--deobf", type=Path, default=DEFAULT_BINARY)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ensure_clean()
    policy = read_policy(POLICY_PATH)
    if not DEFAULT_GOLDEN.is_file():
        raise RefusalError(
            f"{DEFAULT_GOLDEN} is missing: run `python -m benchmarks.adversarial` and commit it"
        )
    generate(DEFAULT_PROCESSED, DEFAULT_MANIFEST, DEFAULT_OUT, DEFAULT_GOLDEN)
    version = deobf_version(args.deobf)

    def normalizer(texts: Sequence[str]) -> list[str]:
        return normalize(args.deobf, texts)

    sample = load_sample(DEFAULT_OUT)
    normalized = normalized_sample(sample, normalizer)
    models = (
        (newest_model_dir(BASELINE_MODELS_DIR), "tfidf"),
        (newest_model_dir(BERT_MODELS_DIR), "onnx"),
    )
    quality: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    for model_dir, backend in models:
        rows, row_intervals = score_model(model_dir, backend, version, policy, sample, normalized)
        quality += rows
        intervals += row_intervals

    test = load_split(DEFAULT_PROCESSED, "test", DEFAULT_MANIFEST)
    test_ids = test.column("text_sha256").to_pylist()
    test_texts = test.column("text_raw").to_pylist()
    all_normal = [
        text
        for text, labels in zip(test_texts, test.column("labels").to_pylist(), strict=True)
        if labels == NORMAL
    ]
    toxic = [i for i, row in enumerate(sample.y) if row.any()]
    deobfuscator = deobfuscator_metrics(
        version,
        {sample.ids[i]: normalized.clean[i] for i in toxic},
        {family: {sample.ids[i]: normalized.families[family][i] for i in toxic} for family in FAMILIES},
        all_normal,
        normalizer(all_normal),
    )
    corpora = sorted(LEXICON_CORPORA.glob("clean_*.txt"))
    profanity, profanity_detail = measure_profanity(
        args.deobf, dict(zip(test_ids, test_texts, strict=True)), corpora, SEED
    )

    ensure_clean()
    path = publish(
        "quality",
        {
            "environment": environment(),
            "dataset": dataset_section(DEFAULT_GOLDEN, DEFAULT_MANIFEST),
            "models": [model_section(model_dir) for model_dir, _ in models],
            "policy": policy_section(policy),
            "deobfuscator": deobfuscator,
            "quality": quality,
            "profanity": profanity,
        },
        PARTS,
        RESULTS,
    )
    # The report schema has no field for intervals, so they are a second file of the same run.
    report = json.loads(path.read_text(encoding="utf-8"))
    extra = RESULTS / path.name.replace("report-", "intervals-")
    extra.write_text(
        json.dumps(
            {
                "report": path.name,
                "git_commit": report["git_commit"],
                "bootstrap": {
                    "n_resamples": N_RESAMPLES,
                    "seed": BOOTSTRAP_SEED,
                    "confidence": CONFIDENCE,
                    "unit": "message",
                    "strata": "label combination",
                },
                "quality": intervals,
                "profanity": profanity_detail,
            },
            indent=1,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("intervals written to %s", extra)


if __name__ == "__main__":
    main()
