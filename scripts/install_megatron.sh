#!/usr/bin/env bash
# Install a standalone Python 3.12 virtual environment for the Megatron-Core +
# Megatron-Bridge trainer worker (`metrl` + `metrl-engine-megatron`).
#
# Applies the verified workarounds for Megatron-Bridge 0.8.0 + Megatron-Core
# 0.21.0 + Transformer Engine 2.22.0 on Linux x86_64 CUDA 13:
#   1. Pre-fetches `flashinfer_cubin==0.7.6` (verified SHA-256) from its
#      GitHub release into a local find-links cache.
#   2. Compiles requirements with `--exclude` dropping `nemo-lens` (whose
#      upstream wheel requires Python >=3.13) and `flashinfer-jit-cache*`
#      (inference-only wheels not on PyPI), while pinning
#      `megatron-core==0.21.0` and `transformer-engine{,-cu13}==2.22.0`.
#   3. Skips `fast-hadamard-transform>=1.1.0` (its PyPI sdist has no C/CUDA
#      sources; only guarded-imported by unused DSA attention).
#   4. Builds pure-C++ `transformer-engine-torch==2.22.0` with pip CUDA headers
#      (`nvidia-cuda-crt`, `nvidia-curand`), requiring only `g++` (no `nvcc`).
#
# Environment variables:
#   VENV_DIR      Target virtualenv path (default: .venv-megatron)
#   DEPS_ONLY     When "1", install only third-party GPU dependencies (for Docker caching)
#   METRL_WHEEL   Optional path to a prebuilt `metrl-*.whl`; editable install when unset
#   ENGINE_WHEEL  Optional path to a prebuilt `metrl_engine_megatron-*.whl`; editable install when unset
#   CACHE_DIR     Directory for cached find-links wheels (default: ${HOME}/.cache/metrl-gpu)
#   MAX_JOBS      Parallel C++ build jobs for transformer-engine-torch (default: nproc)
#   UV_INDEX_URL  Optional PyPI mirror (e.g. https://mirrors.aliyun.com/pypi/simple/)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-megatron}"
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache/metrl-gpu}"
MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 8)}"

MEGATRON_BRIDGE_VERSION="0.8.0"
MEGATRON_CORE_VERSION="0.21.0"
TE_VERSION="2.22.0"
FLASHINFER_CUBIN_VERSION="0.7.6"
FLASHINFER_CUBIN_WHEEL="flashinfer_cubin-${FLASHINFER_CUBIN_VERSION}-py3-none-any.whl"
# https://flashinfer.ai/whl/flashinfer-cubin/ only links here; it does not host the file.
FLASHINFER_CUBIN_URL="https://github.com/flashinfer-ai/flashinfer/releases/download/v${FLASHINFER_CUBIN_VERSION}/${FLASHINFER_CUBIN_WHEEL}"
FLASHINFER_CUBIN_SHA256="e96f034a667dd726f7dcd693f2cbce96ccca488e6fe6b1e4c3e249f56d0a3219"

TMP_DIR="$(mktemp -d)"
CUBIN_TMP=""
trap 'rm -rf "${TMP_DIR}" ${CUBIN_TMP:+"${CUBIN_TMP}"}' EXIT

mkdir -p "${CACHE_DIR}"
CUBIN_PATH="${CACHE_DIR}/${FLASHINFER_CUBIN_WHEEL}"
if [[ ! -f "${CUBIN_PATH}" ]] || ! echo "${FLASHINFER_CUBIN_SHA256}  ${CUBIN_PATH}" | sha256sum -c - >/dev/null 2>&1; then
    echo "==> Downloading ${FLASHINFER_CUBIN_WHEEL} (1.69 GB)"
    CUBIN_TMP="$(mktemp "${CACHE_DIR}/${FLASHINFER_CUBIN_WHEEL}.tmp.XXXXXX")"
    curl --proto '=https' --tlsv1.2 -fL --retry 3 --retry-delay 5 -o "${CUBIN_TMP}" "${FLASHINFER_CUBIN_URL}"
    echo "${FLASHINFER_CUBIN_SHA256}  ${CUBIN_TMP}" | sha256sum -c -
    mv "${CUBIN_TMP}" "${CUBIN_PATH}"
    CUBIN_TMP=""
fi

echo "==> Creating Python 3.12 virtualenv at ${VENV_DIR}"
uv venv --clear --python 3.12 "${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"

cat > "${TMP_DIR}/requirements.in" <<EOF
megatron-bridge==${MEGATRON_BRIDGE_VERSION}
megatron-core==${MEGATRON_CORE_VERSION}
transformer-engine==${TE_VERSION}
transformer-engine-cu13==${TE_VERSION}
# transformer-engine-torch==2.22.0 includes torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp,
# which torch 2.16 removed; match sglang==1.0.1's exact torch==2.15.0 pin.
torch==2.15.0
flashinfer-python==${FLASHINFER_CUBIN_VERSION}
flashinfer-cubin==${FLASHINFER_CUBIN_VERSION}
# A dependency of the excluded transformer-engine-torch, resolved here since
# that package installs with --no-deps.
nvdlfw-inspect
uvloop>=0.24
EOF

cat > "${TMP_DIR}/excludes.txt" <<'EOF'
nemo-lens
fast-hadamard-transform
transformer-engine-torch
flashinfer-jit-cache
flashinfer-jit-cache-sm80
flashinfer-jit-cache-sm89
flashinfer-jit-cache-sm90a
flashinfer-jit-cache-sm100a
flashinfer-jit-cache-sm103a
flashinfer-jit-cache-sm110a
flashinfer-jit-cache-sm120f
flashinfer-jit-cache-sm121a
EOF

echo "==> Resolving Megatron-Bridge ${MEGATRON_BRIDGE_VERSION} dependency graph"
uv pip compile "${TMP_DIR}/requirements.in" \
    --python "${VENV_DIR}/bin/python" \
    --exclude "${TMP_DIR}/excludes.txt" \
    --find-links "${CACHE_DIR}" \
    --output-file "${TMP_DIR}/requirements.txt"

echo "==> Installing resolved Python wheels"
uv pip install --no-deps \
    --find-links "${CACHE_DIR}" \
    -r "${TMP_DIR}/requirements.txt"

echo "==> Installing pip CUDA C++ headers and building transformer-engine-torch==${TE_VERSION}"
uv pip install --no-deps \
    "nvidia-cuda-crt==13.2.86" \
    "nvidia-curand==10.4.5.76" \
    "setuptools>=75" \
    "wheel" \
    "packaging" \
    "pybind11>=2.13"

# Point TE's C++ build at the pip-installed CUDA headers inside the venv.
SITE_PKGS="$("${VENV_DIR}/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export CPLUS_INCLUDE_PATH="${SITE_PKGS}/nvidia/cu13/include:${SITE_PKGS}/nvidia/cuda_crt/include:${SITE_PKGS}/nvidia/curand/include${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
export MAX_JOBS="${MAX_JOBS}"
export NVTE_BUILD_MAX_JOBS="${MAX_JOBS}"
uv pip install --no-deps --no-build-isolation "transformer-engine-torch==${TE_VERSION}"

if [[ "${DEPS_ONLY:-0}" == "1" ]]; then
    echo "==> Third-party Megatron dependencies installed in ${VENV_DIR}"
    exit 0
fi

if [[ -n "${METRL_WHEEL:-}" ]]; then
    echo "==> Installing prebuilt metrl wheel ${METRL_WHEEL}"
    uv pip install --no-deps "${METRL_WHEEL}"
else
    # `maturin develop` would also install the root project's `dev` group
    # (tinker, pytest, mlx, ...) and upgrade the resolved numpy past mistral-common's cap.
    echo "==> Building metrl._core wheel into ${VENV_DIR}"
    uv pip install --no-deps -e "${REPO_ROOT}"
fi

echo "==> Installing metrl-engine-megatron"
if [[ -n "${ENGINE_WHEEL:-}" ]]; then
    uv pip install --no-deps "${ENGINE_WHEEL}"
else
    uv pip install --no-deps -e "${REPO_ROOT}/engines/megatron"
fi

echo "==> Megatron trainer environment ready at ${VENV_DIR}"
