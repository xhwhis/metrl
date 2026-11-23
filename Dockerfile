# Images for `metrl-server` (target `server`) and the mock worker (target
# `worker`), as `docker compose --profile cluster` runs them. Minimal: they
# run as root and carry the default configs, which the environment overrides.

# Python for the worker's wheel, Rust for both builds.
FROM python:3.14-trixie AS toolchain
COPY --from=rust:1.100-trixie /usr/local/cargo /usr/local/cargo
COPY --from=rust:1.100-trixie /usr/local/rustup /usr/local/rustup
COPY --from=astral/uv:0.13.9 /uv /usr/local/bin/uv
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .

FROM toolchain AS server-build
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=metrl-server-target \
    cargo build --locked --release -p metrl-bin --bin metrl-server \
    && cp target/release/metrl-server /usr/local/bin/

# The worker's wheel, the mock engine, and the locked dependencies, in a venv
# the runtime image copies as is; both images keep Python at the same path.
FROM toolchain AS worker-build
ENV MATURIN_PEP517_ARGS=--locked
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=metrl-worker-target \
    --mount=type=cache,target=/root/.cache/uv \
    uv build --wheel --out-dir /dist . \
    && uv build --wheel --out-dir /dist engines/mock \
    && uv export --frozen --no-dev --no-emit-workspace --no-hashes -o /dist/requirements.txt \
    && uv venv /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install -r /dist/requirements.txt /dist/*.whl

FROM debian:trixie-slim AS server
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=server-build /usr/local/bin/metrl-server /usr/local/bin/
COPY config/server.toml /etc/metrl/server.toml
ENTRYPOINT ["metrl-server", "--config", "/etc/metrl/server.toml"]

FROM python:3.14-slim-trixie AS worker
COPY --from=worker-build /opt/venv /opt/venv
COPY config/worker.toml /etc/metrl/worker.toml
ENV PATH=/opt/venv/bin:$PATH
ENTRYPOINT ["metrl-worker", "--config", "/etc/metrl/worker.toml"]
