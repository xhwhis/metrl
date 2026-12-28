# Production GPU trainer image running Megatron-Core 0.21 + Megatron-Bridge 0.8
# + Transformer Engine 2.22 on Python 3.12 + CUDA 13.
#
# Build:
#   docker build -f docker/megatron.Dockerfile -t metrl-worker-megatron .

FROM python:3.12-trixie AS wheel-build
COPY --from=rust:1.100-trixie /usr/local/cargo /usr/local/cargo
COPY --from=rust:1.100-trixie /usr/local/rustup /usr/local/rustup
COPY --from=astral/uv:0.13.9 /uv /usr/local/bin/uv
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
ARG UV_INDEX_URL
ENV MATURIN_PEP517_ARGS=--locked
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=metrl-megatron-wheel \
    uv build --wheel --out-dir /dist . \
    && uv build --wheel --out-dir /dist engines/megatron

FROM python:3.12-slim-trixie AS runtime
COPY --from=astral/uv:0.13.9 /uv /usr/local/bin/uv
RUN useradd --uid 65532 --user-group --no-create-home --home-dir /tmp \
    --shell /usr/sbin/nologin nonroot \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libnuma1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# Install third-party GPU dependencies before mounting `/dist` so code edits do
# not bust this layer.
COPY scripts/install_megatron.sh /src/scripts/install_megatron.sh
ARG UV_INDEX_URL
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cache/metrl-gpu \
    DEPS_ONLY=1 VENV_DIR=/opt/venv bash /src/scripts/install_megatron.sh \
    && rm -rf /src/scripts
RUN --mount=type=bind,from=wheel-build,source=/dist,target=/dist \
    VIRTUAL_ENV=/opt/venv UV_COMPILE_BYTECODE=1 uv pip install --no-deps /dist/*.whl
COPY config/worker-megatron.toml /etc/metrl/worker.toml
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    TRITON_CACHE_DIR=/tmp/triton \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WORKDIR /tmp
USER 65532:65532
HEALTHCHECK --interval=10s --timeout=5s --start-period=10m --start-interval=1s \
    CMD ["metrl-worker", "--config", "/etc/metrl/worker.toml", "health"]
ENTRYPOINT ["metrl-worker", "--config", "/etc/metrl/worker.toml"]
