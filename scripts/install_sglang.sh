#!/usr/bin/env bash
# Install a standalone Python 3.12 virtual environment for the SGLang 1.0
# sampler worker (`metrl` + `metrl-engine-sglang` + `sglang[all]==1.0.1`).
#
# Environment variables:
#   VENV_DIR      Target virtualenv path (default: .venv-sglang)
#   DEPS_ONLY     When "1", install only third-party GPU dependencies (for Docker caching)
#   METRL_WHEEL   Optional path to a prebuilt `metrl-*.whl`; editable install when unset
#   ENGINE_WHEEL  Optional path to a prebuilt `metrl_engine_sglang-*.whl`; editable install when unset
#   UV_INDEX_URL  Optional PyPI mirror (e.g. https://mirrors.aliyun.com/pypi/simple/)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-sglang}"
SGLANG_VERSION="1.0.1"

echo "==> Creating Python 3.12 virtualenv at ${VENV_DIR}"
uv venv --clear --python 3.12 "${VENV_DIR}"
export VIRTUAL_ENV="${VENV_DIR}"

echo "==> Installing sglang[all]==${SGLANG_VERSION} and runtime deps (binary wheels only)"
# Resolve from PyPI (or `UV_INDEX_URL`) so `torch 2.15.0` (CUDA 13.2) matches
# `install_megatron.sh` without cross-index resolution issues or mirror breakage.
uv pip install \
    --only-binary :all: \
    --index-url "${UV_INDEX_URL:-https://pypi.org/simple}" \
    "sglang[all]==${SGLANG_VERSION}" \
    "uvloop>=0.24" \
    "huggingface-hub>=1.0"

if [[ "${DEPS_ONLY:-0}" == "1" ]]; then
    echo "==> Third-party SGLang dependencies installed in ${VENV_DIR}"
    exit 0
fi

if [[ -n "${METRL_WHEEL:-}" ]]; then
    echo "==> Installing prebuilt metrl wheel ${METRL_WHEEL}"
    uv pip install --no-deps "${METRL_WHEEL}"
else
    # `maturin develop` would also install the root project's `dev` group
    # (tinker, pytest, mlx, ...) and upgrade pinned dependencies such as numpy.
    echo "==> Building metrl._core wheel into ${VENV_DIR}"
    uv pip install --no-deps -e "${REPO_ROOT}"
fi

echo "==> Installing metrl-engine-sglang"
if [[ -n "${ENGINE_WHEEL:-}" ]]; then
    uv pip install --no-deps "${ENGINE_WHEEL}"
else
    uv pip install --no-deps -e "${REPO_ROOT}/engines/sglang"
fi

echo "==> SGLang worker environment ready at ${VENV_DIR}"
