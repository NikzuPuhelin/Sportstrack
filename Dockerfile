# syntax=docker/dockerfile:1
#
# ReplayMaster backend as a container.
#
#   docker compose up -d                       (see docker-compose.yml: volumes, cameras, the access token)
#   docker build -t replaymaster .             CPU-only PyTorch (a ~1 GB image); the model files are baked in
#   docker build -t replaymaster --build-arg TORCH_INDEX= .            the default PyTorch build (CUDA; several GB)
#   docker build -t replaymaster --build-arg BAKE_MODELS=0 .           leave the model files out (a volume holds them)
#   docker build -t replaymaster --build-arg EXTRAS= --build-arg REQUIRE_MODELS=0 .   no detection stack: demo and replay only
#
# The container runs as an unprivileged user, listens on 0.0.0.0:8765 (so it always has an access token: kept in
# /data/config/token, or given as REPLAYMASTER_TOKEN) and keeps everything it writes in /data.

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# "" for the default (CUDA) build of PyTorch; the CPU index is a fraction of the size
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# the detection stack (Ultralytics, PyTorch); "" for a backend that only runs the demo and replays recordings
ARG EXTRAS=models
# download the model files into the image (checked against their checksums), so the container is ready at once
ARG BAKE_MODELS=1
# 0: be ready without the models (use it together with EXTRAS=)
ARG REQUIRE_MODELS=1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libglib: OpenCV; v4l-utils: `v4l2-ctl --list-devices` to see which cameras the container can use
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 v4l-utils \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN if [ -n "$EXTRAS" ] && [ -n "$TORCH_INDEX" ]; then \
        pip install torch torchvision --index-url "$TORCH_INDEX"; \
    fi \
 && pip install "/src${EXTRAS:+[$EXTRAS]}" \
 && if pip show opencv-python >/dev/null 2>&1; then \
        v="$(pip show opencv-python-headless | sed -n 's/^Version: //p')" \
     && pip uninstall -y opencv-python opencv-python-headless \
     && pip install "opencv-python-headless==$v"; \
    fi \
 && rm -rf /src

# an unprivileged user; the cameras are reached through the `video` group (compose: group_add)
RUN groupadd --system --gid 10001 replaymaster \
 && useradd --system --uid 10001 --gid replaymaster --groups video \
        --home-dir /data --no-create-home --shell /usr/sbin/nologin replaymaster \
 && mkdir -p /data /opt/replaymaster/models \
 && chown replaymaster:replaymaster /data /opt/replaymaster/models

ENV REPLAYMASTER_HOST=0.0.0.0 \
    REPLAYMASTER_PORT=8765 \
    REPLAYMASTER_DATA_DIR=/data \
    REPLAYMASTER_CONFIG_DIR=/data/config \
    REPLAYMASTER_CACHE_DIR=/data/cache \
    REPLAYMASTER_SESSIONS_DIR=/data/sessions \
    REPLAYMASTER_MODELS_DIR=/opt/replaymaster/models

# ready (/readyz) only when the models are in place; 0 for a backend that only runs the demo and replays recordings
ENV REPLAYMASTER_REQUIRE_MODELS=${REQUIRE_MODELS}

USER replaymaster
RUN if [ -n "$EXTRAS" ] && [ "$BAKE_MODELS" = "1" ]; then sportstrack models fetch; fi

VOLUME ["/data"]
EXPOSE 8765

# ready = the models and folders are in place (503 until they are); `sportstrack health` is the probe
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD ["sportstrack", "health", "--ready"]

STOPSIGNAL SIGTERM
ENTRYPOINT ["sportstrack"]
CMD ["serve"]
