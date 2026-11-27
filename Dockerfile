# Images for `metrl-server` (target `server`) and the mock worker (target
# `worker`), as `docker compose --profile cluster` runs them, for linux/amd64
# and linux/arm64. Both run as the unprivileged uid 65532 and write nothing but
# the server's heap profiles, to /tmp, so they run on a read-only root
# filesystem with a tmpfs there, and check their own health on the system port.
# They carry the default configs, owned by root so the user cannot change them,
# which the environment overrides.

# Python for the worker's wheel, Rust for both builds, and the image's C
# toolchain for the server's jemalloc.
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

# Each platform keeps its own target directory, so building both on one host
# neither rebuilds on every switch nor writes one directory from two builds.
FROM toolchain AS server-build
ARG TARGETARCH
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=metrl-server-target-$TARGETARCH \
    cargo build --locked --release -p metrl-bin --bin metrl-server \
    && cp target/release/metrl-server /usr/local/bin/

# The worker's wheel, the mock engine, and the locked dependencies, in a venv
# the runtime image copies as is; both images keep Python at the same path.
FROM toolchain AS worker-build
ARG TARGETARCH
ENV MATURIN_PEP517_ARGS=--locked
# The worker cannot write its own packages, so their bytecode is compiled here.
ENV UV_COMPILE_BYTECODE=1
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=metrl-worker-target-$TARGETARCH \
    --mount=type=cache,target=/root/.cache/uv \
    uv build --wheel --out-dir /dist . \
    && uv build --wheel --out-dir /dist engines/mock \
    && uv export --frozen --no-dev --no-emit-workspace --no-hashes -o /dist/requirements.txt \
    && uv venv /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install -r /dist/requirements.txt /dist/*.whl

# glibc, CA certificates, and the `nonroot` user (65532); no shell or package
# manager.
FROM gcr.io/distroless/cc-debian13:nonroot AS server
COPY --from=server-build /usr/local/bin/metrl-server /usr/local/bin/
COPY config/server.toml /etc/metrl/server.toml
HEALTHCHECK --interval=10s --timeout=5s --start-period=1m --start-interval=1s \
    CMD ["metrl-server", "--config", "/etc/metrl/server.toml", "health"]
ENTRYPOINT ["metrl-server", "--config", "/etc/metrl/server.toml"]

FROM python:3.14-slim-trixie AS worker
RUN useradd --uid 65532 --user-group --no-create-home --home-dir /nonexistent \
    --shell /usr/sbin/nologin nonroot
COPY --from=worker-build /opt/venv /opt/venv
COPY config/worker.toml /etc/metrl/worker.toml
ENV PATH=/opt/venv/bin:$PATH
USER 65532:65532
# An engine may load its model for minutes before the system port answers.
HEALTHCHECK --interval=10s --timeout=5s --start-period=10m --start-interval=1s \
    CMD ["metrl-worker", "--config", "/etc/metrl/worker.toml", "health"]
ENTRYPOINT ["metrl-worker", "--config", "/etc/metrl/worker.toml"]
