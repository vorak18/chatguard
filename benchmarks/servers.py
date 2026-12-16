"""Starts ml.server and the Go service as child processes and waits until they are ready."""

import logging
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import grpc
import numpy as np
from chatguard.v1 import inference_pb2, inference_pb2_grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

from ml.eval.metrics import FloatArray
from ml.server.backends import Scorer

log = logging.getLogger(__name__)

ML_PORT = 15051
HTTP_PORT = 18080
LOGS = Path("var/bench/logs")
# A CPU without AVX2 needs about a minute to load and warm the ONNX model.
READY_TIMEOUT = 300.0


def _port_is_free(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _stop(process: "subprocess.Popen[bytes]") -> None:
    if process.poll() is None:
        if sys.platform == "win32":
            # The venv python.exe is a launcher: the interpreter is its child.
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=True
            )
        else:
            process.terminate()
    process.wait(timeout=30)


@contextmanager
def _child(command: Sequence[str], port: int, log_path: Path, ready: Callable[[], bool]) -> Iterator[None]:
    if not _port_is_free(port):
        raise RuntimeError(f"port {port} is taken; stop whatever listens there before a benchmark run")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + READY_TIMEOUT
            while not ready():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{command[0]} did not become ready, see {log_path}")
                time.sleep(1.0)
            yield
            if process.poll() is not None:
                raise RuntimeError(f"{command[0]} exited during the run, see {log_path}")
        finally:
            _stop(process)


def _grpc_serving(address: str) -> bool:
    with grpc.insecure_channel(address) as channel:
        try:
            reply = health_pb2_grpc.HealthStub(channel).Check(health_pb2.HealthCheckRequest(), timeout=2)
        except grpc.RpcError as exc:
            log.debug("ml.server not up yet: %s", exc)
            return False
    return bool(reply.status == health_pb2.HealthCheckResponse.SERVING)


def _http_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
        log.debug("service not up yet: %s", exc)
        return False


@contextmanager
def ml_server(model_dir: Path, *args: str, log_name: str = "ml.log") -> Iterator[str]:
    """Yields the address of a serving ml.server; args are passed to it."""
    address = f"127.0.0.1:{ML_PORT}"
    command = [sys.executable, "-m", "ml.server", "--model-dir", str(model_dir), "--listen", address, *args]
    with _child(command, ML_PORT, LOGS / log_name, lambda: _grpc_serving(address)):
        yield address


@contextmanager
def chatguard(binary: Path, policy: Path, ml_address: str) -> Iterator[str]:
    """Yields the base URL of a ready service."""
    url = f"http://127.0.0.1:{HTTP_PORT}"
    command = [
        str(binary),
        "-config",
        str(policy),
        "-listen",
        f"127.0.0.1:{HTTP_PORT}",
        "-ml-addr",
        ml_address,
    ]
    with _child(command, HTTP_PORT, LOGS / "chatguard.log", lambda: _http_ready(f"{url}/readyz")):
        yield url


def model_info(address: str) -> inference_pb2.ModelInfo:
    with grpc.insecure_channel(address) as channel:
        stub = inference_pb2_grpc.ToxicityClassifierStub(channel)
        info: inference_pb2.ModelInfo = stub.GetModelInfo(inference_pb2.GetModelInfoRequest(), timeout=30)
        return info


@contextmanager
def scorer(address: str) -> Iterator[Scorer]:
    """A Scorer that sends each batch to the server; batches must fit its max_batch_size."""
    with grpc.insecure_channel(address) as channel:
        stub = inference_pb2_grpc.ToxicityClassifierStub(channel)

        def score(texts: Sequence[str]) -> FloatArray:
            items = [inference_pb2.Item(id=str(i), text=text) for i, text in enumerate(texts)]
            reply = stub.ClassifyBatch(inference_pb2.ClassifyBatchRequest(items=items), timeout=120)
            rows = [(p.obscenity, p.insult, p.threat) for p in reply.predictions]
            return np.array(rows, dtype=np.float64)

        yield score
