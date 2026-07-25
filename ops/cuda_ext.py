"""Lazy loaders for the optional CUDA implementations."""

from __future__ import annotations
import hashlib
import importlib.util
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_SPLAT_EXT = None
_KD_EXT = None


def _load(name: str, sources: list[Path]):
    # PyTorch otherwise compiles every architecture supported by this CUDA
    # toolkit, which makes a first build unnecessarily slow and memory hungry.
    if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    digest = hashlib.sha1(b"".join(p.read_bytes() for p in sources)).hexdigest()[:12]
    build = Path(__file__).parent.parent / ".cache" / "cuda_extensions" / digest
    build.mkdir(parents=True, exist_ok=True)
    module_name = f"{name}_{digest}"
    library = build / f"{module_name}.so"
    if library.is_file():
        spec = importlib.util.spec_from_file_location(module_name, library)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    return load(
        name=module_name,
        sources=[str(p) for p in sources],
        build_directory=str(build),
        verbose=False,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_cflags=["-O3"],
        with_cuda=True,
    )


def _available():
    return torch.cuda.is_available() and os.getenv("EVENT_SSL_DISABLE_CUDA_EXT") != "1"


def extension():
    global _SPLAT_EXT
    if not _available():
        return None
    if _SPLAT_EXT is None:
        root = Path(__file__).parent
        _SPLAT_EXT = _load(
            "event_ssl_splat",
            [
                root / "forward_splat" / "bindings.cpp",
                root / "forward_splat" / "splat_cuda.cu",
            ],
        )
    return _SPLAT_EXT


def kd_extension():
    global _KD_EXT
    if not _available():
        return None
    if _KD_EXT is None:
        root = Path(__file__).parent
        _KD_EXT = _load(
            "event_ssl_kd",
            [
                root / "kd_forest" / "bindings.cpp",
                root / "kd_forest" / "kd_forest_cuda.cu",
            ],
        )
    return _KD_EXT
