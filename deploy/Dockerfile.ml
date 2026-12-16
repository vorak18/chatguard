# syntax=docker/dockerfile:1
# Build context: the repository root. The model is not baked in: compose mounts
# var/models read-only at /app/var/models.

FROM ghcr.io/astral-sh/uv:0.13.6 AS uv

FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH
WORKDIR /app

# Base dependencies plus the serve group only: no torch, no dev tools.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group serve --no-install-project

COPY gen/python gen/python
COPY ml ml

RUN useradd --system --no-create-home chatguard
USER chatguard

ENV ML_LISTEN_ADDR=0.0.0.0:15051 \
    ML_BACKEND=onnx
EXPOSE 15051
ENTRYPOINT ["python", "-m", "ml.server"]
