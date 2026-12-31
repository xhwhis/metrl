# Hawk links against compiler internals and only runs on this exact toolchain.
hawk_toolchain := "1.100.0"

# `time-in-test` is ignored: Rust unit tests already inject `std::time::Instant`
# (whose only constructor is `Instant::now()`), and Python tests drive real
# multi-process clusters, timeouts, and benchmarks.
deslop_flags := "--all-features --ignore time-in-test --allow .deslop-please.allow"

default:
    @just --list

# Install Python deps, build metrl._core with stubs, and install git hooks
setup:
    uv sync
    uv run --no-sync maturin develop --uv --generate-stubs
    prek install

# Start Postgres and the object store, and create the bucket
up:
    docker compose -f docker/compose.yaml up -d --wait
    docker compose -f docker/compose.yaml run --rm rustfs-init

# Stop the cluster, Postgres, and the object store while keeping their data
down:
    docker compose -f docker/compose.yaml --profile cluster --profile observability down

# Delete all local data and recreate the schema
db-reset:
    docker compose -f docker/compose.yaml --profile cluster --profile observability down --volumes
    docker compose -f docker/compose.yaml up -d --wait
    docker compose -f docker/compose.yaml run --rm rustfs-init
    cargo run -p metrl-bin --bin metrl-server -- migrate

# Run the server against local dependencies
dev: up
    METRL_OBJECT__SECRET_ACCESS_KEY=metrl-dev-secret cargo run -p metrl-bin --bin metrl-server

# Run a worker against the local object store; config/worker-mlx.toml runs MLX on Qwen3-0.6B
worker config="config/worker.toml":
    METRL_OBJECT__SECRET_ACCESS_KEY=metrl-dev-secret uv run --no-sync metrl-worker --config {{config}}

# Three servers behind a load balancer on 7580 and a mock worker, built from this checkout;
# `just cluster observability` adds Grafana on 3000 with their metrics and traces
cluster *profiles: up
    OTLP_ENDPOINT={{ if profiles =~ "observability" { "http://lgtm:4317" } else { "" } }} \
        docker compose -f docker/compose.yaml --profile cluster {{ prepend("--profile ", profiles) }} up -d --build --wait

# Create an API key for an org and print it
key org:
    cargo run -q -p metrl-bin --bin metrl-server -- key create --org {{org}}

# RL acceptance on Qwen3-0.6B against `just dev` and `just worker config/worker-mlx.toml`
rl key:
    TINKER_API_KEY={{key}} uv run --no-sync python scripts/rl_loop.py

fmt:
    cargo fmt --all
    RUST_LOG=warn taplo fmt
    uv run --no-sync ruff check --fix .
    uv run --no-sync ruff format .

lint:
    cargo shear
    typos
    RUST_LOG=warn taplo check
    RUST_LOG=warn taplo fmt --check
    cargo fmt --all --check
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo +{{hawk_toolchain}} hawk check -D warnings --exclude-crate metrl_proto
    deslop-please {{deslop_flags}}
    uv run --no-sync ruff check .
    uv run --no-sync ruff format --check .
    uv run --no-sync ty check

# metrl._core with fail points and its stubs, as the tests use it; `check` builds it before
# `lint`, so `ty` checks the current stubs
_wheel:
    uv run --no-sync maturin develop --uv --generate-stubs --features failpoints

test: up _wheel
    cargo nextest run --workspace --all-targets --all-features --no-tests=pass
    RUSTFLAGS="--cfg shuttle" cargo nextest run -p metrl-worker --lib
    cargo build -p metrl-bin --bin metrl-server --features failpoints
    uv run --no-sync pytest -q

# E2E on the MLX engine with a tiny Qwen3; macOS only, outside `check`
test-mlx: up _wheel
    cargo build -p metrl-bin --bin metrl-server --features failpoints
    uv run --no-sync pytest -q tests/test_mlx.py

# Disaggregated and SPMD GPU E2E on Megatron trainer + SGLang sampler; Linux CUDA only, outside `check`
test-gpu:
    cargo build -p metrl-bin --bin metrl-server --features failpoints
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${METRL_TRAINER_GPU:-0}}" "${METRL_MEGATRON_VENV:-.venv-megatron}/bin/python" -m unittest discover -s engines/megatron/tests -p "test_*.py" -v
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${METRL_SAMPLER_GPU:-1}}" "${METRL_SGLANG_VENV:-.venv-sglang}/bin/python" -m unittest discover -s engines/sglang/tests -p "test_*.py" -v
    uv run --no-sync pytest -q tests/gpu

# Everything CI checks except the stable toolchain, image build, and macOS MLX job
check: _wheel lint test

# Regenerate proto/tinker.proto from the locked tinker SDK
tinker-proto:
    uv run --no-sync python scripts/dump_tinker_proto.py

# Scenario benchmarks on release builds and the mock engine, as median integer ms; outside
# `check`. The release wheel stays installed until `just test` or `just setup` rebuilds it.
bench *args: up
    cargo build --release -p metrl-bin --bin metrl-server
    uv run --no-sync maturin develop --release --uv --generate-stubs
    METRL_TEST_SERVER=target/release/metrl-server uv run --no-sync python scripts/bench.py {{args}}

# Record a CPU profile of the server with samply
profile:
    cargo build --profile profiling -p metrl-bin --bin metrl-server
    samply record target/profiling/metrl-server

# Model-check the TLA+ protocol specs with everystate; outside `check`
specs:
    everystate -workers auto docs/specs/LeaseOwnership.tla
    everystate -config docs/specs/LeaseOwnershipStaleTop.cfg docs/specs/LeaseOwnership.tla
    everystate -config docs/specs/LeaseOwnershipJoinTop.cfg docs/specs/LeaseOwnership.tla
    everystate -workers auto docs/specs/FencingAndEnd.tla
    everystate -config docs/specs/FencingAndEndLiveness.cfg docs/specs/FencingAndEnd.tla
    everystate -config docs/specs/FencingAndEndSameGenSwitch.cfg docs/specs/FencingAndEnd.tla
    everystate -workers auto docs/specs/RecoveryAndSweep.tla
    everystate -workers auto -config docs/specs/RecoveryAndSweepUpload.cfg docs/specs/RecoveryAndSweep.tla
    everystate -workers auto -config docs/specs/RecoveryAndSweepTaskUpload.cfg docs/specs/RecoveryAndSweep.tla
    everystate -workers auto -config docs/specs/RecoveryAndSweepTrim.cfg docs/specs/RecoveryAndSweep.tla
    everystate -workers auto -config docs/specs/RecoveryAndSweepNoop.cfg docs/specs/RecoveryAndSweep.tla
    everystate -workers auto docs/specs/GapAndFailMissing.tla
    everystate -config docs/specs/GapAndFailMissingLive.cfg docs/specs/GapAndFailMissing.tla
    everystate -workers auto docs/specs/CheckpointRetention.tla
    everystate -workers auto -config docs/specs/CheckpointRetentionUpload.cfg docs/specs/CheckpointRetention.tla
    everystate -config docs/specs/CheckpointRetentionLiveness.cfg docs/specs/CheckpointRetention.tla
    everystate -workers auto docs/specs/SamplingFutures.tla
    everystate -workers auto -config docs/specs/SamplingFuturesProbe.cfg docs/specs/SamplingFutures.tla
    everystate -workers auto -config docs/specs/SamplingFuturesPause.cfg docs/specs/SamplingFutures.tla
    everystate -workers auto -config docs/specs/SamplingFuturesPauseProbe.cfg docs/specs/SamplingFutures.tla
    everystate -config docs/specs/SamplingFuturesLiveness.cfg docs/specs/SamplingFutures.tla
    everystate -config docs/specs/SamplingFuturesFlapLiveness.cfg docs/specs/SamplingFutures.tla
    everystate -config docs/specs/SamplingFuturesPauseLiveness.cfg docs/specs/SamplingFutures.tla
    everystate -config docs/specs/SamplingFuturesDropLiveness.cfg docs/specs/SamplingFutures.tla
    everystate -config docs/specs/SamplingFuturesEvict.cfg docs/specs/SamplingFutures.tla
