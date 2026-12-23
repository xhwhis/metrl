"""Runtime CUDA toolkit shim for SGLang JIT kernels on hosts without a system
CUDA installation.

SGLang 1.0 JIT-compiles Hopper (`sm_90a`) kernels using `nvcc` and `ninja`,
linking against `-L$CUDA_HOME/lib64 -lcudart`. When no system CUDA toolkit is
installed, pip's `nvidia-cuda-nvcc` and `nvidia-cuda-runtime` wheels provide
`nvidia/cu13/{bin,include,lib,nvvm,cccl}` (with `libcudart.so.13` instead of
`lib64/libcudart.so`). This module builds a temporary `CUDA_HOME` directory
exposing that layout before SGLang imports `deep_gemm` or spawns its scheduler.
"""

import atexit
import os
import shutil
import site
import sysconfig
import tempfile
from pathlib import Path


def ensure_cuda_toolchain(explicit_cuda_home: str | None = None) -> Path | None:
    """Ensures `CUDA_HOME` and `PATH` expose `nvcc`, `ninja`, and `lib64/libcudart.so`.
    Returns the temporary shim directory if one was created, otherwise `None`."""
    # The environment's own `bin/`, where the `ninja` and `nvcc` wheels install;
    # resolving `sys.executable` would follow a venv's symlink to the base Python.
    _prepend_path(Path(sysconfig.get_path("scripts")))

    if explicit_cuda_home:
        home = Path(explicit_cuda_home)
        if not (home / "bin" / "nvcc").is_file():
            raise ValueError(f"sglang cuda_home {home} does not contain bin/nvcc")
        os.environ["CUDA_HOME"] = str(home)
        _prepend_path(home / "bin")
        return None

    env_home = os.environ.get("CUDA_HOME")
    if env_home and _has_complete_toolkit(Path(env_home)):
        _prepend_path(Path(env_home) / "bin")
        return None

    system_cuda = Path("/usr/local/cuda")
    if _has_complete_toolkit(system_cuda):
        os.environ["CUDA_HOME"] = str(system_cuda)
        _prepend_path(system_cuda / "bin")
        return None

    cu_root = _find_pip_cuda_root()
    if cu_root is None:
        return None

    shim = Path(tempfile.mkdtemp(prefix="metrl-sglang-cuda-"))
    atexit.register(shutil.rmtree, shim, True)
    for subdir in ("bin", "include", "nvvm", "cccl", "crt"):
        src = cu_root / subdir
        if src.exists():
            (shim / subdir).symlink_to(src)
    lib64 = shim / "lib64"
    lib64.mkdir()
    lib_dir = cu_root / "lib"
    if lib_dir.is_dir():
        for entry in lib_dir.iterdir():
            (lib64 / entry.name).symlink_to(entry)
        cudart = lib64 / "libcudart.so"
        if not cudart.exists():
            if cudart.is_symlink():
                cudart.unlink()
            versioned = sorted(
                (p for p in lib_dir.glob("libcudart.so.*") if p.exists()),
                key=_so_version_key,
            )
            if versioned:
                cudart.symlink_to(versioned[-1])

    os.environ["CUDA_HOME"] = str(shim)
    _prepend_path(shim / "bin")
    return shim


def _has_complete_toolkit(root: Path) -> bool:
    return (root / "bin" / "nvcc").is_file() and (
        (root / "lib64" / "libcudart.so").exists() or (root / "lib" / "libcudart.so").exists()
    )


def _find_pip_cuda_root() -> Path | None:
    search_roots = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        search_roots.append(site.getusersitepackages())
    for base in search_roots:
        nvidia = Path(base) / "nvidia"
        for version_dir in ("cu13", "cu12"):
            root = nvidia / version_dir
            if (root / "bin" / "nvcc").is_file():
                return root
    return None


def _so_version_key(path: Path) -> tuple[tuple[int, int | str], ...]:
    suffix = path.name.removeprefix("libcudart.so.")
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in suffix.split("."))


def _prepend_path(directory: Path) -> None:
    current = os.environ.get("PATH", "")
    target = str(directory)
    parts = [p for p in current.split(os.pathsep) if p and p != target]
    os.environ["PATH"] = os.pathsep.join([target, *parts])
