"""ClassifyBatch and GetModelInfo with admission control in front of the model."""

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import NoReturn

import grpc
from chatguard.v1 import inference_pb2
from google.protobuf.message import DecodeError

from ml.eval.metrics import FloatArray
from ml.server.backends import FAMILY_BERT, FAMILY_TFIDF, LoadedModel

log = logging.getLogger(__name__)

FAMILIES = {
    FAMILY_TFIDF: inference_pb2.MODEL_FAMILY_TFIDF_LINEAR,
    FAMILY_BERT: inference_pb2.MODEL_FAMILY_RUBERT_TINY2,
}
WARMUP_TEXT = "прогрев модели перед первым запросом"


@dataclass(frozen=True)
class ServiceConfig:
    workers: int = 1  # batches inside the model at once
    queue_size: int = 8  # batches allowed to wait for a worker
    max_batch_size: int = 64
    # The service caps raw text at 1024 bytes; normalization can double it (Latin to Cyrillic).
    max_text_bytes: int = 4096
    ewma_alpha: float = 0.2
    # Applied to the estimate each time an idle server refuses a deadline, see _refuse_deadline.
    estimate_decay: float = 0.95


class ToxicityService:
    """Holds the model and the admission state; all state is touched on the event loop only."""

    def __init__(self, config: ServiceConfig) -> None:
        if config.workers < 1 or config.queue_size < 0:
            raise ValueError("workers must be at least 1 and queue_size at least 0")
        self.config = config
        self._model: LoadedModel | None = None
        self._pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="inference")
        self._slots = asyncio.Semaphore(config.workers)
        self._admitted = 0  # waiting or running
        self._running = 0
        self._estimate = 0.0  # EWMA of the forward pass of one batch, seconds

    async def load(self, loader: Callable[[], LoadedModel]) -> None:
        """Loads and warms the model off the event loop; requests are UNAVAILABLE until it returns."""
        loop = asyncio.get_running_loop()
        model = await loop.run_in_executor(self._pool, loader)
        warmup = [WARMUP_TEXT] * self.config.max_batch_size
        # The first pass pays for lazy allocation, so only the second one seeds the estimate.
        await loop.run_in_executor(self._pool, model.score, warmup)
        _, self._estimate = await loop.run_in_executor(self._pool, _timed, model.score, warmup)
        self._model = model
        log.info(
            "model %s ready: backend %s, warm-up batch of %d took %.1f ms",
            model.model_id,
            model.backend,
            len(warmup),
            self._estimate * 1e3,
        )

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    async def get_model_info(
        self, _: inference_pb2.GetModelInfoRequest, context: grpc.aio.ServicerContext
    ) -> inference_pb2.ModelInfo:
        model = await self._require_model(context)
        return inference_pb2.ModelInfo(
            model_id=model.model_id,
            family=FAMILIES[model.family],
            normalizer_version=model.normalizer_version,
            max_batch_size=self.config.max_batch_size,
            max_text_bytes=self.config.max_text_bytes,
            train_data_sha256=model.train_data_sha256,
        )

    async def classify_batch(
        self, raw: bytes, context: grpc.aio.ServicerContext
    ) -> inference_pb2.ClassifyBatchResponse:
        """Takes the serialized request: a parse failure has to become INVALID_ARGUMENT, not INTERNAL."""
        model = await self._require_model(context)
        request = await self._parse(raw, context)
        if request.model_id and request.model_id != model.model_id:
            await _abort(context, grpc.StatusCode.NOT_FOUND, f"model {request.model_id!r} is not loaded")
        scores, seconds = await self._infer(model, [item.text for item in request.items], context)
        predictions = [
            inference_pb2.Prediction(id=item.id, obscenity=row[0], insult=row[1], threat=row[2])
            for item, row in zip(request.items, scores.tolist(), strict=True)
        ]
        log.info("batch of %d scored in %.2f ms", len(predictions), seconds * 1e3)
        return inference_pb2.ClassifyBatchResponse(
            predictions=predictions, model_id=model.model_id, inference_micros=round(seconds * 1e6)
        )

    async def _require_model(self, context: grpc.aio.ServicerContext) -> LoadedModel:
        if self._model is None:
            await _abort(context, grpc.StatusCode.UNAVAILABLE, "model not loaded yet")
        return self._model

    async def _parse(
        self, raw: bytes, context: grpc.aio.ServicerContext
    ) -> inference_pb2.ClassifyBatchRequest:
        invalid = grpc.StatusCode.INVALID_ARGUMENT
        try:
            request = inference_pb2.ClassifyBatchRequest.FromString(raw)
        except DecodeError as exc:
            await _abort(context, invalid, f"request does not parse (text must be UTF-8): {exc}")
        limit = self.config.max_batch_size
        if not request.items:
            await _abort(context, invalid, "empty batch")
        if len(request.items) > limit:
            await _abort(context, invalid, f"{len(request.items)} items, max_batch_size is {limit}")
        if len({item.id for item in request.items}) != len(request.items):
            await _abort(context, invalid, "duplicate item ids")
        for item in request.items:
            size = len(item.text.encode("utf-8"))
            if size > self.config.max_text_bytes:
                await _abort(
                    context,
                    invalid,
                    f"item {item.id!r}: {size} bytes, max_text_bytes is {self.config.max_text_bytes}",
                )
        return request

    async def _infer(
        self, model: LoadedModel, texts: Sequence[str], context: grpc.aio.ServicerContext
    ) -> tuple[FloatArray, float]:
        if self._admitted >= self.config.workers + self.config.queue_size:
            await _abort(context, grpc.StatusCode.RESOURCE_EXHAUSTED, "batch queue is full")
        self._admitted += 1
        submitted = False
        try:
            await self._wait_for_slot(context)
            future = asyncio.get_running_loop().run_in_executor(self._pool, _timed, model.score, texts)
            self._running += 1
            future.add_done_callback(self._finished)
            submitted = True
            try:
                # A cancelled RPC must not free the slot while the thread is still in the model.
                return await asyncio.shield(future)
            except Exception as exc:
                # _finished has already logged the traceback.
                await _abort(context, grpc.StatusCode.INTERNAL, f"inference failed: {type(exc).__name__}")
        finally:
            if not submitted:
                self._admitted -= 1

    async def _wait_for_slot(self, context: grpc.aio.ServicerContext) -> None:
        """Returns holding a worker slot, or aborts once the deadline cannot fit the estimate."""
        remaining = context.time_remaining()
        budget = None if remaining is None else remaining - self._estimate
        if budget is not None and budget <= 0:
            await self._refuse_deadline(context)
        try:
            async with asyncio.timeout(budget):
                await self._slots.acquire()
        except TimeoutError:
            await self._refuse_deadline(context)
        # The estimate may have grown while this batch was waiting.
        remaining = context.time_remaining()
        if remaining is not None and remaining < self._estimate:
            self._slots.release()
            await self._refuse_deadline(context)

    async def _refuse_deadline(self, context: grpc.aio.ServicerContext) -> NoReturn:
        estimate = self._estimate
        # Only a batch that runs updates the estimate. Without this decay one slow batch could
        # push it above every caller's deadline, and the server would refuse traffic for good.
        if self._running == 0:
            self._estimate *= self.config.estimate_decay
        await _abort(
            context,
            grpc.StatusCode.DEADLINE_EXCEEDED,
            f"deadline shorter than the batch estimate of {estimate * 1e3:.1f} ms",
        )

    def _finished(self, future: "asyncio.Future[tuple[FloatArray, float]]") -> None:
        self._running -= 1
        self._admitted -= 1
        self._slots.release()
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            self._estimate += self.config.ewma_alpha * (future.result()[1] - self._estimate)
        else:
            # Logged here, not in the handler: the RPC that asked for the batch may be gone.
            log.error("inference failed", exc_info=error)


async def _abort(context: grpc.aio.ServicerContext, code: grpc.StatusCode, detail: str) -> NoReturn:
    await context.abort(code, detail)
    raise AssertionError("abort returned")


def _timed(score: Callable[[Sequence[str]], FloatArray], texts: Sequence[str]) -> tuple[FloatArray, float]:
    started = time.perf_counter()
    scores = score(texts)
    return scores, time.perf_counter() - started
