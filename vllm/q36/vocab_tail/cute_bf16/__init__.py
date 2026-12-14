# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_KERNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dense_gemm_persistent.py")

@dataclass(frozen=True)
class Tactic:
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    two_cta: bool
    swap: bool
    raster: str
    split_k: int = 1
    max_ab_stages: int = 0

    @property
    def name(self) -> str:
        return (
            f"cutedsl_sm107_bf16_t{self.tile_m}x{self.tile_n}_c{self.cluster_m}x{self.cluster_n}_"
            f"{2 if self.two_cta else 1}cta_swap{int(self.swap)}_r{self.raster}"
            + (f"_k{self.split_k}" if self.split_k > 1 else "")
            + (f"_s{self.max_ab_stages}" if self.max_ab_stages else "")
        )

TACTICS: tuple[Tactic, ...] = (

    Tactic(128, 32, 2, 1, False, True, "m"),
    Tactic(128, 128, 2, 2, True, False, "n"),
    Tactic(256, 160, 4, 1, True, True, "n"),
    Tactic(256, 192, 4, 1, True, True, "n"),
    Tactic(256, 224, 4, 1, True, True, "n"),
    Tactic(256, 256, 4, 1, True, True, "n"),

    Tactic(64, 32, 1, 1, False, True, "m", 3, 8),
    Tactic(128, 64, 2, 1, True, False, "m", 1, 8),
    Tactic(128, 64, 1, 1, False, False, "m"),
    Tactic(128, 48, 2, 1, True, False, "m", 2, 8),
    Tactic(128, 96, 2, 1, True, False, "m", 2, 8),
    Tactic(128, 96, 2, 1, True, False, "m", 1, 8),
    Tactic(256, 96, 2, 1, True, False, "m", 1, 8),
    Tactic(256, 160, 2, 1, True, False, "n"),
    Tactic(256, 256, 2, 1, True, False, "n"),
    Tactic(128, 256, 2, 1, True, False, "n"),
)
BY_NAME: dict[str, Tactic] = {t.name: t for t in TACTICS}

def tactic(name: str) -> Tactic:
    try:
        return BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown q36 BF16 tactic {name!r}; known: {', '.join(BY_NAME)}") from None

@functools.cache
def available() -> bool:

    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
    except Exception as e:  # noqa: BLE001
        logger.warning("q36 CuTe BF16 GEMM unavailable: %s", e)
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10

_lock = threading.Lock()

@functools.cache
def _max_active_clusters(cluster_size: int) -> int:
    import cutlass.utils

    return int(cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size))

def _compile_fn(t: Tactic, pdl: bool, mac: int) -> Callable[[], object]:
    def compile_kernel():
        import cutlass
        import cutlass.cute as cute

        from vllm.q36.vocab_tail.cute_bf16.dense_gemm_persistent import PersistentDenseGemmKernel as Kernel

        kernel = Kernel(
            cutlass.Float32,
            t.two_cta,
            (t.tile_m, t.tile_n),
            (t.cluster_m, t.cluster_n),
            True,
            1,
            t.raster,
            q36k_use_pdl=pdl,
            q36k_weight="a" if t.swap else "b",
            q36k_split_k=t.split_k,
            q36k_max_ab_stages=t.max_ab_stages,
        )
        sym_m = cute.sym_int()
        sym_n = cute.sym_int(divisibility=8)
        sym_k = cute.sym_int(divisibility=8)
        mk = cute.runtime.make_fake_compact_tensor
        x = mk(cutlass.BFloat16, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16)
        w = mk(cutlass.BFloat16, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16)
        y = mk(cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(kernel.wrapper_tvm, x, w, y, mac, stream, t.swap, options="--enable-tvm-ffi")

    return compile_kernel

def _disk_name(t: Tactic, pdl: bool, mac: int) -> str:
    return f"{t.name}_pdl{int(pdl)}_mac{mac}"

_compiled: dict[tuple[str, bool], object] = {}

def get(name: str, pdl: bool) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:

    key = (name, pdl)
    fn = _compiled.get(key)
    if fn is not None:
        return fn  # type: ignore[return-value]
    with _lock:
        fn = _compiled.get(key)
        if fn is not None:
            return fn  # type: ignore[return-value]
        t = tactic(name)
        mac = _max_active_clusters(t.cluster_m * t.cluster_n * t.split_k)
        compile_kernel = _compile_fn(t, pdl, mac)
        try:
            from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

            fn = build_and_load_cute_dsl_kernel(
                "q36_vt_bf16", _disk_name(t, pdl, mac), compile_kernel, extra_key_files=[_KERNEL_FILE]
            )
        except ImportError:
            fn = compile_kernel()
        _compiled[key] = fn
        return fn  # type: ignore[return-value]

def gemm(x: torch.Tensor, w: torch.Tensor, name: str, pdl: bool, out: torch.Tensor | None = None) -> torch.Tensor:

    m = x.shape[0]
    y = out if out is not None else torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
    if m > 0:
        get(name, pdl)(x, w, y)
    return y
