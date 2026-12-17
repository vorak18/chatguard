import copy
from typing import Any

import pytest

from benchmarks.plots.readme_tables import (
    END,
    START,
    Sources,
    check,
    claims,
    render_block,
    replace_block,
)

SOURCES = Sources(
    report="report-x.json",
    intervals="intervals-x.json",
    baseline="ml/reports/baseline.json",
    rubert="ml/reports/rubert_tiny2.json",
)
BERT, TFIDF = "rubert_tiny2-x", "tfidf_linear-x"
LABELS = ("obscenity", "insult", "threat")


def quality_row(model: str, condition: str, family: str, policy: float | None) -> dict[str, Any]:
    return {
        "model_id": model,
        "condition": condition,
        "family": family,
        "n_toxic": 800,
        "n_normal": 800,
        "metrics": {
            "pr_auc_macro": 0.9,
            "recall_at_policy": policy,
            "fpr_at_policy": None if policy is None else 0.0125,
        },
    }


def interval_row(model: str, condition: str, family: str, policy: bool) -> dict[str, Any]:
    ci: dict[str, list[float]] = {"pr_auc_macro": [0.85, 0.95]}
    if policy:
        ci |= {"recall_at_policy": [0.7, 0.9], "fpr_at_policy": [0.01, 0.02]}
    return {"model_id": model, "condition": condition, "family": family, "ci95": ci}


def stage(scenario: str, rps: int, batch: float, shed: int) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "model_id": BERT,
        "target_rps": rps,
        "achieved_rps": float(rps),
        "mean_batch_size": batch,
        "requests": 1000,
        "errors": 2,
        "shed": shed,
        "latency_ms": {"p50": 4.5, "p90": 6.0, "p99": 10.25, "p999": 18.75, "max": 24.0},
    }


def model_report(family: str) -> dict[str, Any]:
    recall = {label: {"recall": 0.9, "ci95": [0.8, 0.95], "n_pos": 10, "n_neg": 90} for label in LABELS}
    pr_auc = {label: {"value": 0.8, "ci95": [0.7, 0.9], "n_pos": 10} for label in LABELS}
    pr_auc["macro"] = {"value": 0.85, "ci95": [0.8, 0.9], "n": 100}
    return {
        "family": family,
        "git_commit": "abcdef0123456789",
        "n_parameters": 29194707,
        "metrics": {
            "pr_auc": pr_auc,
            "macro_f1": {"value": 0.8, "ci95": [0.75, 0.85], "n": 100},
            "recall_at_fpr": {"0.01": recall},
        },
        "inference_cpu_batch32": {"median_ms": 114.19, "p95_ms": 187.76},
    }


@pytest.fixture
def inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    families = ("masks", "holdout")
    quality = []
    cis = []
    for model, policy in ((BERT, 0.8), (TFIDF, None)):
        quality.append(quality_row(model, "clean", "all", policy))
        cis.append(interval_row(model, "clean", "all", policy is not None))
        for condition in ("obfuscated_raw", "obfuscated_deobf"):
            for family in (*families, "all"):
                quality.append(quality_row(model, condition, family, policy))
                cis.append(interval_row(model, condition, family, policy is not None))
    report = {
        "git_commit": "9da8b5a2fc7914b7b1dc6a19cb6eb83cc89eb149",
        "environment": {
            "os": "Windows 10",
            "cpu": "Xeon",
            "cpu_cores": 20,
            "ram_gb": 15.9,
            "inference_backend": "onnx",
            "in_docker": False,
        },
        "models": [
            {"model_id": BERT, "family": "rubert_tiny2", "params": 29194707},
            {"model_id": TFIDF, "family": "tfidf_linear", "params": 942360},
        ],
        "quality": quality,
        "deobfuscator": {
            "restoration_rate": 0.5,
            "clean_change_rate": 0.035,
            "n_clean": 20364,
            "by_family": {"masks": 0.0, "holdout": 0.25},
        },
        "profanity": {
            "detected_obfuscated_raw": 0.7,
            "detected_obfuscated_deobf": 0.9,
            "n_reference": 2445,
            "n_clean_corpus": 430,
            "false_positive_rate_clean": 0.0,
            "by_family": {
                "masks": {"raw": 1.0, "deobf": 0.99},
                "holdout": {"raw": 0.5, "deobf": 0.5},
            },
        },
        "load": [
            stage("service_http", 100, 1.0, 0),
            stage("service_http", 250, 2.0, 0),
            stage("service_http", 500, 8.0, 250),
            stage("ml_grpc_direct", 100, 1.0, 0),
            stage("ml_grpc_direct", 100, 8.0, 0),
        ],
    }
    intervals = {"quality": cis}
    return report, intervals, model_report("tfidf_linear"), model_report("rubert_tiny2")


def test_block_has_all_tables_and_sources(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    assert block.startswith(START) and block.endswith(END)
    assert "| rubert-tiny2 | 29 194 707 |" in block
    assert "0.800 (0.700-0.900)" in block
    assert "114.2" in block and "187.8" in block
    assert "| rubert-tiny2 | 29 194 707 | 114.2 | 187.8 | 10.2 |" in block
    assert "| baseline TF-IDF + LR | 942 360 | 114.2 | 187.8 | - |" in block
    assert "| 500 | 500.0 | 8.0 | 4.5 | 10.2 | 18.8 | 2 | 25.0 % |" in block
    assert "`report-x.json`" in block and "`9da8b5a`" in block and "`abcdef0`" in block


def test_batch_one_only_in_grpc_table(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    grpc = block.split("gRPC")[-1]
    assert "| 100 | 100.0 | 8.0 |" not in grpc


def test_replace_block_keeps_surrounding_text(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    text = f"before\n{START}\nSTALE\n{END}\nafter\n"
    result = replace_block(text, block)
    assert result.startswith("before\n") and result.endswith("\nafter\n")
    assert "STALE" not in result


def test_replace_block_rejects_missing_markers() -> None:
    with pytest.raises(ValueError, match="results:start"):
        replace_block("no markers here", "x")


def test_check_passes_for_fresh_block_and_fails_on_edited_number(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    readme = f"{block}\nclean 3.5 %\n"
    assert check(readme, *inputs, sources=SOURCES) == []
    tampered = readme.replace("114.2", "99.9")
    problems = check(tampered, *inputs, sources=SOURCES)
    assert problems and "results block differs" in problems[0]


def test_check_reports_number_without_source(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    problems = check(f"{block}\nthe model is 77.7 % accurate\n", *inputs, sources=SOURCES)
    assert any("77.7 %" in p for p in problems)


def test_check_ignores_fenced_code(inputs: Any) -> None:
    block = render_block(*inputs, sources=SOURCES)
    readme = f'{block}\n```\n{{"insult": 0.0010166033}}\n```\n3.5 %\n'
    assert check(readme, *inputs, sources=SOURCES) == []


def test_claims_come_from_the_reports(inputs: Any) -> None:
    report, intervals, baseline, rubert = copy.deepcopy(inputs)
    report["deobfuscator"]["clean_change_rate"] = 0.1
    result = claims(report, intervals, baseline, rubert)
    assert result["clean_change_rate"] == "10.0 %"
    assert result["http_shed_at_500"] == "25.0 %"
    assert result["fpr_ooc_deobf"] == "1.25 %"
