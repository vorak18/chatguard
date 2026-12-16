"""The grpc.aio server: ToxicityClassifier next to grpc.health.v1."""

from collections.abc import Callable

import grpc
from chatguard.v1 import inference_pb2
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from ml.server.backends import LoadedModel
from ml.server.service import ServiceConfig, ToxicityService

SERVICE_NAME = inference_pb2.DESCRIPTOR.services_by_name["ToxicityClassifier"].full_name
# "" is the health of the server as a whole.
HEALTH_NAMES = ("", SERVICE_NAME)


class ModelServer:
    """Listens first and loads second, so health reports NOT_SERVING instead of refusing connections."""

    def __init__(self, config: ServiceConfig, loader: Callable[[], LoadedModel], address: str) -> None:
        self._loader = loader
        self._address = address
        self._service = ToxicityService(config)
        self._health = health.aio.HealthServicer()
        self._server = grpc.aio.server()
        self._server.add_generic_rpc_handlers((_handlers(self._service),))
        health_pb2_grpc.add_HealthServicer_to_server(self._health, self._server)

    async def start(self) -> int:
        """Starts listening and returns the bound port."""
        port: int = self._server.add_insecure_port(self._address)
        if port == 0:
            raise OSError(f"cannot listen on {self._address}")
        await self._set_health(health_pb2.HealthCheckResponse.NOT_SERVING)
        await self._server.start()
        return port

    async def load(self) -> None:
        await self._service.load(self._loader)
        await self._set_health(health_pb2.HealthCheckResponse.SERVING)

    async def wait(self) -> None:
        await self._server.wait_for_termination()

    async def stop(self, grace: float | None) -> None:
        await self._health.enter_graceful_shutdown()
        await self._server.stop(grace)
        self._service.close()

    async def _set_health(self, status: "health_pb2.HealthCheckResponse.ServingStatus") -> None:
        for name in HEALTH_NAMES:
            await self._health.set(name, status)


def _handlers(service: ToxicityService) -> grpc.GenericRpcHandler:
    """Registered by hand: the generated registration parses requests before the handler runs."""
    return grpc.method_handlers_generic_handler(
        SERVICE_NAME,
        {
            "ClassifyBatch": grpc.unary_unary_rpc_method_handler(
                service.classify_batch,
                response_serializer=inference_pb2.ClassifyBatchResponse.SerializeToString,
            ),
            "GetModelInfo": grpc.unary_unary_rpc_method_handler(
                service.get_model_info,
                request_deserializer=inference_pb2.GetModelInfoRequest.FromString,
                response_serializer=inference_pb2.ModelInfo.SerializeToString,
            ),
        },
    )
