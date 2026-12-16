"""`make serve-ml`: serves the newest trained model over gRPC until SIGINT or SIGTERM."""

import argparse
import asyncio
import logging
import os
import signal
from pathlib import Path

from ml.server.app import ModelServer
from ml.server.backends import BERT_MODELS_DIR, load_model, newest_model_dir
from ml.server.service import ServiceConfig

log = logging.getLogger("ml.server")

# Below the dynamic range: Windows reserves blocks of it for Hyper-V, 50051 included.
DEFAULT_LISTEN = "127.0.0.1:15051"
SHUTDOWN_GRACE_SECONDS = 5.0


async def serve(server: ModelServer) -> None:
    port = await server.start()
    log.info("listening on port %d", port)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        # loop.add_signal_handler does not exist on Windows.
        signal.signal(signum, lambda *_: loop.call_soon_threadsafe(stop.set))
    try:
        await server.load()
        await stop.wait()
    finally:
        log.info("shutting down")
        await server.stop(SHUTDOWN_GRACE_SECONDS)


def main() -> None:
    defaults = ServiceConfig()
    env = os.environ.get
    parser = argparse.ArgumentParser(prog="python -m ml.server", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="ML_MODEL_DIR; default: newest rubert-tiny2 run")
    parser.add_argument("--backend", choices=("onnx", "torch", "tfidf"), help="ML_BACKEND; default: manifest")
    parser.add_argument("--listen", default=env("ML_LISTEN_ADDR") or DEFAULT_LISTEN)
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--queue-size", type=int, default=defaults.queue_size)
    parser.add_argument("--max-batch-size", type=int, default=defaults.max_batch_size)
    parser.add_argument("--max-text-bytes", type=int, default=defaults.max_text_bytes)
    parser.add_argument("--intra-op-threads", type=int, default=0, help="0: the runtime default")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = args.model_dir or Path(env("ML_MODEL_DIR") or newest_model_dir(BERT_MODELS_DIR))
    backend = args.backend or env("ML_BACKEND") or None
    config = ServiceConfig(
        workers=args.workers,
        queue_size=args.queue_size,
        max_batch_size=args.max_batch_size,
        max_text_bytes=args.max_text_bytes,
    )

    async def run() -> None:
        server = ModelServer(
            config, lambda: load_model(model_dir, backend, args.intra_op_threads), args.listen
        )
        await serve(server)

    asyncio.run(run())


if __name__ == "__main__":
    main()
