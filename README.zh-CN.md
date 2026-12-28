# Metrl

[English](README.md) | 简体中文

Metrl 是一个支持多副本水平扩展的强化学习（RL）基础设施编排层，对外提供兼容 Tinker SDK
的 HTTP API。Rust 服务端负责 API、调度、持久化任务日志、租约与执行历史；Python
引擎负责计算与显存/内存状态管理。任务日志提供跨节点故障的可恢复性，用户 `save`
在对象存储中生成持久快照。

```diagram
┌──────────┐ HTTP  ┌────────────────────┐ gRPC  ┌────────────────────────────┐
│ Tinker   │──────▶│ server × N         │──────▶│ worker × M                 │
│ SDK      │       │ api · model actors │◀──────│ Rust runtime + Python      │
└──────────┘       │ scheduler · meta   │ peer  │ engine (trainer / sampler) │
                   └──┬──────────────┬──┘       └─────────────┬──────────────┘
                 SQL+CDC         input blobs          weights, outputs
                   ┌──▼───────┐   ┌──▼────────────────────────▼──┐
                   │ Postgres │   │ object store (S3 / RustFS)   │
                   └──────────┘   └──────────────────────────────┘
```

## 核心特性

- **兼容 Tinker SDK 0.43 HTTP API**：支持 LoRA 训练（`forward`、`forward_backward`
  含 `zstd` 压缩、`optim_step` AdamW、按层组开关 `train_attn` / `train_mlp` /
  `train_unembed`）、6 种内置 RL 损失（1-D/2-D 稠密与 CSR `cross_entropy`、
  `importance_sampling`、`ppo`、`cispo`、`dro`、`gspo`）、采样（`asample`、
  `cancel_future`、`retrieve_futures`、`join_sampling_session`、prompt/sample/top-K 与
  target logprobs）、训练/采样/inflight/外部权重 checkpoint、`copy_weights` 零拷贝克隆及
  REST 列表与检索接口。
- **无主多副本控制面**：各 `metrl-server` 通过 Postgres 逻辑复制（二进制 pgoutput CDC）
  维护内存视图，基于 rendezvous hash 竞争 10s 模型租约并以单调 `generation` 做 fencing；
  每 20 步自动生成 auto checkpoint，trainer 故障时自动重放恢复；内存态 `retrieve_futures`
  状态通过 peer RPC 做 3 副本冗余（RF 3）。核心分布式协议均已建立 TLA+ 模型验证
  （见 [docs/specs/README.md](docs/specs/README.md)）。
- **训推分离的多引擎运行时**：统一的 Rust worker 运行时（`metrl._core` + `metrl.worker`，
  基于 `uvloop` 与 PyO3）承载可插拔 Python 引擎：
  - `engines/mock`：零依赖确定性引擎，用于端到端与混沌测试。
  - `engines/mlx`：Apple Silicon 本地开发与小规模 RL 引擎（基于 `mlx-lm`）。
  - `engines/megatron`：NVIDIA CUDA 生产训练引擎（`Megatron-Core 0.21` +
    `Megatron-Bridge 0.8` + `Transformer Engine 2.22`），支持稠密模型、混合 Gated
    DeltaNet VLM（如 `Qwen/Qwen3.8-27B`）以及打包 3-D MoE + PLE 模型（如
    `Qwen/Qwen4-35B-A3B`）。
  - `engines/sglang`：NVIDIA CUDA 生产采样引擎（`SGLang 1.0.1`），支持跨租户连续批处理、
    动态内存多 LoRA 与协作式请求取消。
- **多租户隔离与公平调度**：按 `org_id` 做行级 SQL 与 `orgs/{org_id}/` 对象前缀隔离
  （跨 org 返回 404），API Key 仅存 sha256 哈希并经 CDC 实时吊销；支持按 org 配置模型数、
  待执行任务、并发采样与存储配额；worker 入口门控执行平滑加权轮询（WRR），trainer
  按最少绑定模型优先放置，sampler 按带热点溢出的有界负载 rendezvous hash 路由。
- **可观测性**：系统端口暴露 Prometheus `/metrics`、`/live`、`/ready` 及 Linux jemalloc
  `/debug/pprof/heap`；Rust 与 Python `logging` 统一接入 `tracing` 日志；支持可选 OTLP
  gRPC 链路追踪（W3C `traceparent` 贯穿任务日志与引擎 `ctx.span`），内置开箱即用的
  Grafana 仪表盘。

## 仓库结构

```text
crates/
  common/{config,error,proto,telemetry,types,utils}  工作区公共 crate
  scheduler         无 I/O 纯函数每模型任务日志状态机
  meta              Postgres 访问层、schema.sql、SQL 语句与逻辑复制 CDC
  object            对象存储键规范、checkpoint 清单与清理辅助
  api               Tinker 兼容 HTTP 路由（axum）
  server            模型 actor、租约管理、worker 注册表与 peer 采样服务
  worker            Rust gRPC worker 运行时、WRR 门控与单飞 adapter 加载
  bin               metrl-server 服务端与运维 CLI
  py                metrl-py（src/ → metrl._core）与 metrl/worker/，构建 metrl wheel
engines/
  megatron          NVIDIA GPU 训练引擎（Megatron-Core + Megatron-Bridge）
  sglang            NVIDIA GPU 采样引擎（SGLang 1.0）
  mlx               Apple Silicon 本地训推引擎（MLX）
  mock              用于 E2E 与混沌测试的确定性模拟引擎
proto/              平铺的 protobuf 协议定义（worker、server、peer、tinker）
config/             默认 server/worker TOML 配置与 Grafana 仪表盘
docker/             compose.yaml、Dockerfile（server + mock）、{megatron,sglang}.Dockerfile
docs/               架构决策记录（decisions/）、TLA+ 规约（specs/）、GPU 指南（gpu.md）
scripts/            GPU 环境安装脚本、RL 验收脚本、压测与 proto 同步脚本
tests/              Tinker SDK 端到端、混沌、MLX、GPU 测试与场景基准
```

## 快速开始

### 环境依赖

- Rust nightly（含 `rustfmt` 与 `clippy`）、Rust `1.100.0`（运行 `cargo-hawk`）、`protoc`
- Python 3.12、`uv`、`just`、Docker、`psql`
- 可选开发工具：`prek`、`taplo`、`typos`、`cargo-shear`、`deslop-please`、`cargo-nextest`、
  `samply`、`everystate`

### 1. 本地单节点运行（Mock 或 Apple Silicon MLX）

```sh
just setup
just db-reset                          # 启动 Postgres + RustFS 并初始化 schema
just dev                               # 启动服务端：:7580 (HTTP)、:7581 (gRPC)、:7582 (system)
```

在另一个终端启动 worker 并创建 API Key：

```sh
just worker                            # Mock 引擎（config/worker.toml）
# 或在 Apple Silicon 上使用 MLX：
just worker config/worker-mlx.toml     # MLX 引擎（Qwen/Qwen3-0.6B）

just key local                         # 为 org "local" 生成 tml-... API Key
```

使用标准 Tinker Python SDK 连接：

```python
import tinker

client = tinker.ServiceClient(
    base_url="http://127.0.0.1:7580",
    api_key="tml-...",
)
caps = client.get_server_capabilities()
print([m.model_name for m in caps.supported_models])
```

在 MLX worker 运行时，执行 `just rl <key>` 可运行 `scripts/rl_loop.py`，通过 SDK 对
`Qwen/Qwen3-0.6B` 执行两位数乘法 RL 验收训练。

### 2. 多副本集群与 Grafana（Docker Compose）

使用 `docker/Dockerfile` 启动 3 个 `metrl-server` 副本、Caddy 负载均衡（`127.0.0.1:7580`）
和 1 个 mock worker：

```sh
just cluster                           # 3 服务端 + mock worker + Caddy (:7580)
just cluster observability             # 同上，并附带 Grafana/Prometheus/Tempo (:3000, OTLP :4317)
just key local                         # 为集群数据库创建 API Key
```

停止集群并保留本地 Postgres 与 RustFS 数据：

```sh
just down
```

### 3. 生产 NVIDIA GPU 集群（Megatron + SGLang）

在 Linux CUDA 主机上为训推分离的 GPU worker 构建独立的 Python 3.12 环境或镜像：

```sh
bash scripts/install_megatron.sh       # 创建 .venv-megatron
bash scripts/install_sglang.sh         # 创建 .venv-sglang
```

也可直接构建镜像（`docker/megatron.Dockerfile` 与 `docker/sglang.Dockerfile`）。在 4 卡
（单卡 148 BF16 TFLOPS）上，全链路 `Qwen/Qwen4-35B-A3B`（`r = 16`）在 8 租户多任务下
训练吞吐达到 **20,451 tok/s**（**CUPTI GPU 占用率 95.5–96.2%**，**53.1% 实测 / 49.6% 标称
LoRA MFU**），单任务 4 卡 SPMD 模式（`torchrun`，冻结底座分片 `63.36 -> 15.84 GiB/GPU`，
GPU 分片 `optim_step` 耗时 `26–27 ms`）实测达到 **16,591–18,479 tok/s**。完整配置项、SPMD
启动方式与 `just test-gpu` 说明见 [docs/gpu.md](docs/gpu.md)。

## 运维命令与常用任务

`metrl-server` 内置 schema 初始化、API Key 管理、租户配额和任务尝试记录查询：

```sh
metrl-server migrate
metrl-server key create --org <org>
metrl-server key list [--org <org>]
metrl-server key revoke --hash <sha256>
metrl-server org set-quotas --org <org> [--weight N] [--max-models N] \
    [--max-pending-per-model N] [--max-sampling-inflight N]  # 未传参数将重置为默认/无限制
metrl-server org set-storage-limit --org <org> [--max-bytes N]
metrl-server task attempts --model <model_id> [--seq N]
```

常用 `just` 命令：

| 命令 | 说明 |
| --- | --- |
| `just setup` | 安装 Python 依赖、构建 `metrl._core` 与类型桩、安装 `prek` 钩子 |
| `just fmt` | 格式化 Rust（`rustfmt`）、TOML（`taplo`）与 Python（`ruff`） |
| `just lint` | 运行 `cargo shear`、`typos`、`taplo`、`fmt`、`clippy`、`hawk`、`deslop-please`、`ruff`、`ty` |
| `just test` | 运行 Rust 单元测试、`metrl-worker` shuttle 并发测试以及 Tinker SDK 端到端与混沌测试 |
| `just test-mlx` | 运行 Apple Silicon MLX 端到端测试（`tests/test_mlx.py`） |
| `just test-gpu` | 运行 Megatron + SGLang CUDA 训推分离与 SPMD 多卡端到端测试（`tests/gpu/`） |
| `just check` | 运行 `_wheel`、`lint` 与 `test`（覆盖 CI 除 stable 编译、镜像构建与 macOS MLX 外全部检查） |
| `just bench` | 运行 release 构建下的控制面场景基准测试（`tests/bench.py`） |
| `just specs` | 使用 `everystate` 校验 `docs/specs/` 下全部 TLA+ 分布式协议模型 |
| `just tinker-proto` | 从锁定的 `tinker` SDK 重新生成 `proto/tinker.proto` |

## 文档导航

- [ARCHITECTURE.md](ARCHITECTURE.md)：系统拓扑、控制面、任务日志、采样、checkpoint、
  多租户、可观测性与基准数据。
- [docs/gpu.md](docs/gpu.md)：`engines/megatron` 与 `engines/sglang` 生产 GPU 部署指南。
- [docs/decisions/README.md](docs/decisions/README.md)：全部架构决策记录（ADR `0001`–`0019`）索引。
- [docs/specs/README.md](docs/specs/README.md)：租约、fencing、恢复、checkpoint 保留与采样
  futures 容错的 TLA+ 形式化规约。

## 许可证

本项目以 [Unlicense](LICENSE) 协议发布至公共领域。
