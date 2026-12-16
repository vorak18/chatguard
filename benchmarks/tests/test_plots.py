import json
from pathlib import Path
from typing import Any

from benchmarks.adversarial.perturb import FAMILIES
from benchmarks.plots.render import render

MODELS = (("tfidf_linear-x", "tfidf_linear"), ("rubert_tiny2-x", "rubert_tiny2"))


def metrics(policy: float | None) -> dict[str, Any]:
    return {
        "recall_at_policy": policy,
        "fpr_at_policy": None if policy is None else 0.01,
        "recall_at_fpr_1pct": {"obscenity": 0.5, "insult": 0.6, "threat": 0.7},
    }


def write_inputs(directory: Path) -> tuple[Path, Path]:
    quality, intervals = [], []
    for model_id, family in MODELS:
        policy = 0.8 if family == "rubert_tiny2" else None
        for condition in ("clean", "obfuscated_raw", "obfuscated_deobf"):
            for name in ("all",) if condition == "clean" else (*FAMILIES, "all"):
                key = {"model_id": model_id, "condition": condition, "family": name}
                quality.append(key | {"n_toxic": 10, "n_normal": 10, "metrics": metrics(policy)})
                macro = {"value": 0.6, "ci95": [0.5, 0.7]}
                ci = {} if policy is None else {"recall_at_policy": [0.7, 0.9]}
                intervals.append(key | {"ci95": ci, "recall_at_fpr_1pct_macro": macro})
    load = [
        {
            "scenario": scenario,
            "target_rps": rate,
            "requests": 100,
            "errors": 0,
            "shed": 50 if rate == 500 else 0,
            "mean_batch_size": batch,
            "latency_ms": {"p50": 5.0, "p90": 8.0, "p99": 20.0, "p999": 30.0, "max": 40.0},
        }
        for scenario, batch in (("ml_grpc_direct", 1), ("ml_grpc_direct", 8), ("service_http", 3.5))
        for rate in (100, 500)
    ]
    report = {
        "models": [{"model_id": m, "family": f} for m, f in MODELS],
        "quality": quality,
        "load": load,
        "deobfuscator": {"restoration_rate": 0.5, "by_family": {name: 0.5 for name in FAMILIES}},
        "profanity": {
            "detected_obfuscated_raw": 0.4,
            "detected_obfuscated_deobf": 0.8,
            "by_family": {name: {"raw": 0.4, "deobf": 0.8} for name in FAMILIES},
        },
    }
    paths = directory / "report.json", directory / "intervals.json"
    paths[0].write_text(json.dumps(report), encoding="utf-8")
    paths[1].write_text(json.dumps({"quality": intervals}), encoding="utf-8")
    return paths


def test_every_plot_is_drawn_from_the_json_files(tmp_path: Path) -> None:
    report, intervals = write_inputs(tmp_path)
    written = render(report, intervals, tmp_path / "img")
    assert sorted(path.name for path in written) == [
        "deobf_restoration.png",
        "latency_vs_rps.png",
        "profanity_raw_vs_deobf.png",
        "quality_raw_vs_deobf.png",
    ]
    for path in written:
        assert path.read_bytes().startswith(b"\x89PNG")
