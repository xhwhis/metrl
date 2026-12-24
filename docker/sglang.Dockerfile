# Production GPU sampler image running SGLang 1.0 on Python 3.12 + CUDA 13.
# Separate from docker/Dockerfile (server and mock worker) so CPU CI images stay small and fast.
#
# Build:
#   docker build -f docker/sglang.Dockerfile -t metrl-worker-sglang .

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
    --mount=type=cache,target=/src/target,id=metrl-sglang-wheel \
    uv build --wheel --out-dir /dist . \
    && uv build --wheel --out-dir /dist engines/sglang

FROM python:3.12-slim-trixie AS runtime
COPY --from=astral/uv:0.13.9 /uv /usr/local/bin/uv
RUN useradd --uid 65532 --user-group --no-create-home --home-dir /tmp \
    --shell /usr/sbin/nologin nonroot \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        libnuma1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# Install third-party GPU dependencies before mounting `/dist` so code edits do
# not bust this layer.
COPY scripts/install_sglang.sh /src/scripts/install_sglang.sh
ARG UV_INDEX_URL
RUN --mount=type=cache,target=/root/.cache/uv \
    DEPS_ONLY=1 VENV_DIR=/opt/venv bash /src/scripts/install_sglang.sh \
    && rm -rf /src/scripts
RUN --mount=type=bind,from=wheel-build,source=/dist,target=/dist \
    VIRTUAL_ENV=/opt/venv UV_COMPILE_BYTECODE=1 uv pip install --no-deps /dist/*.whl
COPY config/worker-sglang.toml /etc/metrl/worker.toml
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    TRITON_CACHE_DIR=/tmp/triton
WORKDIR /tmp
USER 65532:65532
HEALTHCHECK --interval=10s --timeout=5s --start-period=10m --start-interval=1s \
    CMD ["metrl-worker", "--config", "/etc/metrl/worker.toml", "health"]
ENTRYPOINT ["metrl-worker", "--config", "/etc/metrl/worker.toml"]
