import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
API_SCHEMA = ROOT / "api" / "moderation.schema.json"
REPORT_SCHEMA = ROOT / "benchmarks" / "schema" / "report.schema.json"

REPORT_REQUIRED = [
    "schema_version",
    "generated_at",
    "git_commit",
    "git_dirty",
    "environment",
    "dataset",
    "models",
    "policy",
]


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def minimal_report() -> dict[str, Any]:
    zeros = "0" * 64
    return {
        "schema_version": 1,
        "generated_at": "1970-01-01T00:00:00Z",
        "git_commit": "0" * 40,
        "git_dirty": True,
        "environment": {
            "os": "fixture",
            "cpu": "fixture",
            "cpu_cores": 1,
            "ram_gb": 0,
            "go_version": "fixture",
            "python_version": "fixture",
        },
        "dataset": {
            "source": "fixture",
            "test_split_sha256": zeros,
            "adversarial_manifest_sha256": zeros,
            "seed": 0,
            "n_toxic": 0,
            "n_normal": 0,
        },
        "models": [{"model_id": "fixture", "family": "tfidf_linear", "normalizer_version": "fixture"}],
        "policy": {"policy_version": "fixture", "calibration_source": "fixture", "profile": "ooc"},
    }


@pytest.mark.parametrize("path", [API_SCHEMA, REPORT_SCHEMA], ids=lambda p: p.name)
def test_schema_is_valid_draft_2020_12(path: Path) -> None:
    schema = load(path)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)


def test_generated_python_stubs_import() -> None:
    from chatguard.v1 import inference_pb2, inference_pb2_grpc

    assert hasattr(inference_pb2_grpc, "ToxicityClassifierStub")
    request = inference_pb2.ClassifyBatchRequest(items=[inference_pb2.Item(id="a", text="b")])
    assert request.items[0].id == "a"
    info = inference_pb2.ModelInfo(model_id="m", normalizer_version="deobf/1")
    assert info.normalizer_version == "deobf/1"


def test_minimal_report_passes_report_schema() -> None:
    validator = Draft202012Validator(load(REPORT_SCHEMA))
    assert list(validator.iter_errors(minimal_report())) == []


def test_uncalibrated_report_is_rejected() -> None:
    validator = Draft202012Validator(load(REPORT_SCHEMA))
    report = minimal_report()
    report["policy"]["calibration_source"] = "uncalibrated"
    errors = list(validator.iter_errors(report))
    assert errors
    assert any("calibration_source" in "/".join(map(str, e.absolute_path)) for e in errors)


@pytest.mark.parametrize("field", REPORT_REQUIRED)
def test_report_without_required_field_is_rejected(field: str) -> None:
    validator = Draft202012Validator(load(REPORT_SCHEMA))
    report = copy.deepcopy(minimal_report())
    del report[field]
    assert not validator.is_valid(report)
