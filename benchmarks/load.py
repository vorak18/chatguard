"""`make bench-load`: the rate ladder against ml.server over gRPC and against the service over HTTP.

Both servers and the load generator share this machine. Each stage is one run of cmd/loadgen.
"""

import argparse
import json
import logging
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from benchmarks import servers
from benchmarks.adversarial.generate import (
    DEFAULT_GOLDEN,
    DEFAULT_OUT,
    MAX_TEXT_BYTES,
    generate,
    write_jsonl,
)
from benchmarks.adversarial.perturb import FAMILIES
from benchmarks.deobf import DEFAULT_BINARY, EXE, normalize
from benchmarks.quality import load_sample
from benchmarks.report import (
    PARTS,
    POLICY_PATH,
    RESULTS,
    RefusalError,
    dataset_section,
    ensure_clean,
    environment,
    model_section,
    policy_section,
    publish,
    read_policy,
)
from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED
from ml.server.backends import BERT_MODELS_DIR, newest_model_dir

log = logging.getLogger("benchmarks.load")

LOADGEN = Path("var/bin") / f"loadgen{EXE}"
CHATGUARD = Path("var/bin") / f"chatguard{EXE}"
BASE_RATES = (100, 250, 500, 1000, 2000)
PROBE_RATES = (50, 25, 10)
MAX_RATE = 64000
BATCH_SIZES = (1, 8, 32)
WARMUP_S = 10
DURATION_S = 60
# Lets queues drain and an open breaker close before the next stage.
COOLDOWN_S = 10
# The ladder stops climbing past BASE_RATES once a stage is this bad.
BREAK_P99_MS = 200.0
BREAK_FAILED = 0.01
# What a rate has to meet to count as sustained. Shed requests count as failed.
SLO_P99_MS = 50.0
SLO_FAILED = 0.001
# mlclient's CallTimeout in the service: the direct scenario gives the model the same budget.
GRPC_TIMEOUT = "500ms"
HTTP_TIMEOUT = "10s"

Stage = Mapping[str, Any]


def _failed(stage: Stage) -> float:
    return float((stage["errors"] + stage["shed"]) / stage["requests"])


def _broken(stage: Stage) -> bool:
    return bool(stage["latency_ms"]["p99"] > BREAK_P99_MS or _failed(stage) > BREAK_FAILED)


def _sustained(stage: Stage) -> bool:
    return bool(stage["latency_ms"]["p99"] < SLO_P99_MS and _failed(stage) < SLO_FAILED)


def ladder(run_stage: Callable[[float], dict[str, Any]]) -> list[dict[str, Any]]:
    """Every base rate, then doubled rates until one breaks, then lower ones if the lowest base rate
    was not sustained. Stages are returned by rising rate."""
    stages = {rate: run_stage(rate) for rate in BASE_RATES}
    rate = BASE_RATES[-1]
    while not _broken(stages[rate]) and rate < MAX_RATE:
        rate *= 2
        stages[rate] = run_stage(rate)
    if not _sustained(stages[BASE_RATES[0]]):
        for rate in PROBE_RATES:
            stages[rate] = run_stage(rate)
            if _sustained(stages[rate]):
                break
    return [stages[rate] for rate in sorted(stages)]


def max_sustained(stages: list[dict[str, Any]]) -> float | None:
    """The highest measured rate with p99 and the failed share within the limits."""
    return max((stage["target_rps"] for stage in stages if _sustained(stage)), default=None)


def write_corpus(out: Path) -> tuple[Path, Path]:
    """Clean and obfuscated messages in turn: as typed for HTTP, normalized for the model."""
    sample = load_sample(out)
    texts = []
    for i, clean in enumerate(sample.clean):
        texts += [clean, sample.families[FAMILIES[i % len(FAMILIES)]][i]]
    # The service refuses longer messages, so the model never sees them either.
    texts = [text for text in texts if len(text.encode()) <= MAX_TEXT_BYTES]
    raw, normalized = out / "load_raw.jsonl", out / "load_norm.jsonl"
    write_jsonl(raw, ({"text": text} for text in texts))
    write_jsonl(normalized, ({"text": text} for text in normalize(DEFAULT_BINARY, texts)))
    return raw, normalized


def loadgen_stage(scenario: str, model_id: str, args: list[str]) -> Callable[[float], dict[str, Any]]:
    def run(rate: float) -> dict[str, Any]:
        time.sleep(COOLDOWN_S)
        command = [str(LOADGEN), "-scenario", scenario, "-model-id", model_id, "-rate", str(rate)]
        command += ["-warmup", f"{WARMUP_S}s", "-duration", f"{DURATION_S}s", *args]
        with (servers.LOGS / "loadgen.log").open("ab") as errors:
            errors.write(f"--- {' '.join(command)}\n".encode())
            errors.flush()
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=errors, timeout=900, check=True)
        stage: dict[str, Any] = json.loads(done.stdout)
        latency = stage["latency_ms"]
        log.info(
            "%s %s: %g rps -> %.1f achieved, p50 %.1f p99 %.1f ms, errors %d, shed %d of %d",
            scenario,
            " ".join(args[-2:]) if scenario == "ml_grpc_direct" else "",
            rate,
            stage["achieved_rps"],
            latency["p50"],
            latency["p99"],
            stage["errors"],
            stage["shed"],
            stage["requests"],
        )
        return stage

    return run


def main() -> None:
    argparse.ArgumentParser(prog="python -m benchmarks.load", description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ensure_clean()
    policy = read_policy(POLICY_PATH)
    if not DEFAULT_GOLDEN.is_file():
        raise RefusalError(
            f"{DEFAULT_GOLDEN} is missing: run `python -m benchmarks.adversarial` and commit it"
        )
    generate(DEFAULT_PROCESSED, DEFAULT_MANIFEST, DEFAULT_OUT, DEFAULT_GOLDEN)
    raw, normalized = write_corpus(DEFAULT_OUT)
    model_dir = newest_model_dir(BERT_MODELS_DIR)
    servers.LOGS.mkdir(parents=True, exist_ok=True)

    stages: list[dict[str, Any]] = []
    with servers.ml_server(model_dir, "--backend", "onnx", log_name="ml-load.log") as address:
        model_id = servers.model_info(address).model_id
        for batch in BATCH_SIZES:
            args = ["-addr", address, "-texts", str(normalized), "-max-text-bytes", "4096"]
            args += ["-timeout", GRPC_TIMEOUT, "-batch", str(batch)]
            measured = ladder(loadgen_stage("ml_grpc_direct", model_id, args))
            log.info("ml_grpc_direct batch %d: sustained %s rps", batch, max_sustained(measured))
            stages += measured
        with servers.chatguard(CHATGUARD, POLICY_PATH, address) as url:
            args = ["-url", url, "-texts", str(raw), "-timeout", HTTP_TIMEOUT]
            measured = ladder(loadgen_stage("service_http", model_id, args))
            log.info("service_http: sustained %s rps", max_sustained(measured))
            stages += measured

    ensure_clean()
    publish(
        "load",
        {
            "environment": environment(),
            "dataset": dataset_section(DEFAULT_GOLDEN, DEFAULT_MANIFEST),
            "models": [model_section(model_dir)],
            "policy": policy_section(policy),
            "load": stages,
        },
        PARTS,
        RESULTS,
    )


if __name__ == "__main__":
    main()
