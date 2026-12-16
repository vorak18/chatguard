"""The gRPC server in-process, with a deterministic scorer in place of a model."""

import asyncio
import os
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import grpc
import numpy as np
import pytest
from chatguard.v1 import inference_pb2, inference_pb2_grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

from ml.eval.metrics import FloatArray
from ml.server.app import ModelServer
from ml.server.backends import LoadedModel
from ml.server.service import ServiceConfig

ROOT = Path(__file__).resolve().parents[2]
SERVICE_NAME = "chatguard.v1.ToxicityClassifier"
HOLD = "hold"
Stub = Any  # grpcio-tools generates no typed async stub


def scores_of(text: str) -> tuple[float, float, float]:
    n = len(text)
    return (n % 10 / 10, n % 7 / 7, n % 3 / 3)


class FakeScorer:
    """Blocks on texts starting with HOLD until released; records calls and concurrency."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.release = threading.Event()
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, texts: Sequence[str]) -> FloatArray:
        with self._lock:
            self.calls.append(list(texts))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if any(text.startswith(HOLD) for text in texts):
                assert self.release.wait(10), "held batch was never released"
            time.sleep(self.delay)
            return np.array([scores_of(text) for text in texts], dtype=np.float64)
        finally:
            with self._lock:
                self.active -= 1

    def scored(self, text: str) -> bool:
        return any(text in call for call in self.calls)


def loaded(scorer: Callable[[Sequence[str]], FloatArray]) -> LoadedModel:
    return LoadedModel(
        model_id="fake-1",
        family="rubert_tiny2",
        normalizer_version="deobf/1",
        train_data_sha256="a" * 64,
        backend="onnx",
        score=scorer,
    )


Body = Callable[[Stub, grpc.aio.Channel], Awaitable[None]]


def run_server(body: Body, scorer: FakeScorer, config: ServiceConfig | None = None) -> None:
    async def scenario() -> None:
        server = ModelServer(config or ServiceConfig(), lambda: loaded(scorer), "127.0.0.1:0")
        port = await server.start()
        try:
            await server.load()
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                await body(inference_pb2_grpc.ToxicityClassifierStub(channel), channel)
        finally:
            scorer.release.set()
            await server.stop(grace=None)

    asyncio.run(scenario())


def request(*texts: str, model_id: str = "") -> inference_pb2.ClassifyBatchRequest:
    items = [inference_pb2.Item(id=f"id-{i}", text=text) for i, text in enumerate(texts)]
    return inference_pb2.ClassifyBatchRequest(items=items, model_id=model_id)


async def status_of(call: Awaitable[object]) -> tuple[grpc.StatusCode, str]:
    with pytest.raises(grpc.aio.AioRpcError) as caught:
        await call
    return caught.value.code(), caught.value.details() or ""


async def until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def test_predictions_keep_request_order_and_ids() -> None:
    texts = ["да", "два слова", "третье сообщение длиннее", ""]
    items = [inference_pb2.Item(id=key, text=text) for key, text in zip("zyxw", texts, strict=True)]

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        response = await stub.ClassifyBatch(inference_pb2.ClassifyBatchRequest(items=items))
        assert [p.id for p in response.predictions] == ["z", "y", "x", "w"]
        for prediction, text in zip(response.predictions, texts, strict=True):
            got = (prediction.obscenity, prediction.insult, prediction.threat)
            assert got == pytest.approx(scores_of(text), abs=1e-6)
        assert response.model_id == "fake-1"

    run_server(body, FakeScorer())


def test_inference_time_is_the_forward_pass() -> None:
    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        response = await stub.ClassifyBatch(request("привет"))
        assert response.inference_micros >= 40_000

    run_server(body, FakeScorer(delay=0.05))


def test_model_info_describes_the_loaded_model() -> None:
    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        info = await stub.GetModelInfo(inference_pb2.GetModelInfoRequest())
        assert info.model_id == "fake-1"
        assert info.family == inference_pb2.MODEL_FAMILY_RUBERT_TINY2
        assert info.normalizer_version == "deobf/1"
        assert info.max_batch_size == 3
        assert info.max_text_bytes == 100
        assert info.train_data_sha256 == "a" * 64

    run_server(body, FakeScorer(), ServiceConfig(max_batch_size=3, max_text_bytes=100))


@pytest.mark.parametrize(
    ("bad", "detail"),
    [
        (inference_pb2.ClassifyBatchRequest(), "empty"),
        (request("да", "ну", "эх", "ой"), "max_batch_size"),
        (
            inference_pb2.ClassifyBatchRequest(
                items=[inference_pb2.Item(id="same", text="да"), inference_pb2.Item(id="same", text="ну")]
            ),
            "duplicate",
        ),
        # Five Cyrillic letters are 10 bytes and pass; six are 12.
        (request("привет"), "max_text_bytes"),
    ],
    ids=["empty batch", "too many items", "duplicate ids", "text too long"],
)
def test_invalid_arguments(bad: inference_pb2.ClassifyBatchRequest, detail: str) -> None:
    scorer = FakeScorer()

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        warmup_calls = len(scorer.calls)
        code, details = await status_of(stub.ClassifyBatch(bad))
        assert code is grpc.StatusCode.INVALID_ARGUMENT
        assert detail in details
        assert len(scorer.calls) == warmup_calls

    run_server(body, scorer, ServiceConfig(max_batch_size=3, max_text_bytes=10))


def test_limits_are_inclusive() -> None:
    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        response = await stub.ClassifyBatch(request("приве", "ну", "эх"))
        assert len(response.predictions) == 3

    run_server(body, FakeScorer(), ServiceConfig(max_batch_size=3, max_text_bytes=10))


def test_text_that_is_not_utf8_is_invalid() -> None:
    valid = request("ab").SerializeToString()
    broken = valid.replace(b"ab", b"\xff\xfe")
    assert broken != valid

    async def body(_: Stub, channel: grpc.aio.Channel) -> None:
        raw_call = channel.unary_unary(f"/{SERVICE_NAME}/ClassifyBatch")
        code, _details = await status_of(raw_call(broken))
        assert code is grpc.StatusCode.INVALID_ARGUMENT

    run_server(body, FakeScorer())


def test_unknown_model_id_is_not_found() -> None:
    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        code, _details = await status_of(stub.ClassifyBatch(request("да", model_id="other")))
        assert code is grpc.StatusCode.NOT_FOUND
        response = await stub.ClassifyBatch(request("да", model_id="fake-1"))
        assert response.model_id == "fake-1"

    run_server(body, FakeScorer())


def test_unavailable_and_not_serving_until_loaded() -> None:
    async def scenario() -> None:
        server = ModelServer(ServiceConfig(), lambda: loaded(FakeScorer()), "127.0.0.1:0")
        port = await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = inference_pb2_grpc.ToxicityClassifierStub(channel)
                health = health_pb2_grpc.HealthStub(channel)
                probes = [health_pb2.HealthCheckRequest(service=name) for name in ("", SERVICE_NAME)]
                for probe in probes:
                    reply = await health.Check(probe)
                    assert reply.status == health_pb2.HealthCheckResponse.NOT_SERVING
                code, _ = await status_of(stub.ClassifyBatch(request("да")))
                assert code is grpc.StatusCode.UNAVAILABLE
                code, _ = await status_of(stub.GetModelInfo(inference_pb2.GetModelInfoRequest()))
                assert code is grpc.StatusCode.UNAVAILABLE

                await server.load()

                for probe in probes:
                    reply = await health.Check(probe)
                    assert reply.status == health_pb2.HealthCheckResponse.SERVING
                assert len((await stub.ClassifyBatch(request("да"))).predictions) == 1
        finally:
            await server.stop(grace=None)

    asyncio.run(scenario())


def test_short_deadline_is_refused_without_running_the_model() -> None:
    scorer = FakeScorer(delay=0.3)

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        code, details = await status_of(stub.ClassifyBatch(request("срочно"), timeout=0.1))
        assert code is grpc.StatusCode.DEADLINE_EXCEEDED
        assert "estimate" in details
        await asyncio.sleep(0.05)
        assert not scorer.scored("срочно")
        response = await stub.ClassifyBatch(request("не срочно"), timeout=5)
        assert len(response.predictions) == 1

    run_server(body, scorer)


def test_estimate_recovers_after_a_slow_spell() -> None:
    scorer = FakeScorer(delay=0.5)

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        scorer.delay = 0.0
        for attempt in range(200):
            try:
                await stub.ClassifyBatch(request("снова быстро"), timeout=0.25)
            except grpc.aio.AioRpcError as error:
                assert error.code() is grpc.StatusCode.DEADLINE_EXCEEDED
            else:
                assert attempt > 0, "the first call must be refused while the estimate is high"
                return
        pytest.fail("the server refused every request; its estimate never came down")

    run_server(body, scorer)


def test_full_queue_is_resource_exhausted() -> None:
    scorer = FakeScorer()

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        running = asyncio.ensure_future(stub.ClassifyBatch(request(f"{HOLD} раз")))
        await until(lambda: scorer.active == 1)
        waiting = asyncio.ensure_future(stub.ClassifyBatch(request("два")))
        await asyncio.sleep(0.1)
        code, _details = await status_of(stub.ClassifyBatch(request("три"), timeout=5))
        assert code is grpc.StatusCode.RESOURCE_EXHAUSTED
        scorer.release.set()
        assert len((await running).predictions) == 1
        assert len((await waiting).predictions) == 1
        assert not scorer.scored("три")
        assert len((await stub.ClassifyBatch(request("четыре"))).predictions) == 1

    run_server(body, scorer, ServiceConfig(workers=1, queue_size=1))


def test_deadline_that_expires_in_the_queue_never_reaches_the_model() -> None:
    scorer = FakeScorer()

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        running = asyncio.ensure_future(stub.ClassifyBatch(request(f"{HOLD} раз")))
        await until(lambda: scorer.active == 1)
        code, _details = await status_of(stub.ClassifyBatch(request("в очереди"), timeout=0.2))
        assert code is grpc.StatusCode.DEADLINE_EXCEEDED
        scorer.release.set()
        await running
        await stub.ClassifyBatch(request("после"))
        assert not scorer.scored("в очереди")

    run_server(body, scorer, ServiceConfig(workers=1, queue_size=4))


def test_an_abandoned_batch_keeps_its_worker_slot() -> None:
    scorer = FakeScorer()

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        code, _details = await status_of(stub.ClassifyBatch(request(f"{HOLD} брошен"), timeout=0.2))
        assert code is grpc.StatusCode.DEADLINE_EXCEEDED
        follower = asyncio.ensure_future(stub.ClassifyBatch(request("следующий")))
        await asyncio.sleep(0.2)
        assert not follower.done()
        scorer.release.set()
        assert len((await follower).predictions) == 1
        assert scorer.max_active == 1

    run_server(body, scorer, ServiceConfig(workers=1, queue_size=4))


def test_at_most_workers_batches_run_at_once() -> None:
    scorer = FakeScorer(delay=0.05)

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        await asyncio.gather(*(stub.ClassifyBatch(request(f"сообщение {i}")) for i in range(8)))
        assert scorer.max_active == 2

    run_server(body, scorer, ServiceConfig(workers=2, queue_size=8))


def test_scorer_failure_is_an_error_and_the_server_keeps_serving() -> None:
    class Failing(FakeScorer):
        def __call__(self, texts: Sequence[str]) -> FloatArray:
            if "сломано" in texts:
                raise RuntimeError("model blew up")
            return super().__call__(texts)

    async def body(stub: Stub, _: grpc.aio.Channel) -> None:
        code, _details = await status_of(stub.ClassifyBatch(request("сломано")))
        assert code is grpc.StatusCode.INTERNAL
        assert len((await stub.ClassifyBatch(request("работает"))).predictions) == 1

    run_server(body, Failing(), ServiceConfig(workers=1, queue_size=0))


def test_server_module_starts_outside_pytest() -> None:
    # pytest puts gen/python on sys.path; `python -m ml.server` has to find the stubs by itself.
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-m", "ml.server", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")
