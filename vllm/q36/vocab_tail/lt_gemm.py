# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import struct

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

PREFIX = "lt"
ALGO_BYTES = 64
WORKSPACE_BYTES = 40 * 1024 * 1024
MAX_ALGOS = 100

def is_lt(name: str) -> bool:
    return name == PREFIX or name.startswith(PREFIX + ":")

def check_name(name: str) -> None:
    if name == PREFIX:
        return
    h = name[len(PREFIX) + 1:]
    if len(h) != 2 * ALGO_BYTES or any(c not in "0123456789abcdef" for c in h):
        raise ValueError(f"cuBLASLt table entry {name!r}: 'lt' or 'lt:' + {2 * ALGO_BYTES} lowercase hex digits")

def short(name: str) -> str:

    if not name.startswith(PREFIX + ":"):
        return name
    w = struct.unpack("8Q", bytes.fromhex(name[len(PREFIX) + 1:]))
    return f"lt[{w[0]:x}.{w[1]:x}.{w[2]:x}]"

@functools.cache
def module():
    from flashinfer.jit.gemm import gen_mm_bf16_cublaslt_module

    return gen_mm_bf16_cublaslt_module().build_and_load()

@functools.cache
def available() -> bool:
    try:
        module()
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("q36 lm_head cuBLASLt bands unavailable (FlashInfer mm_bf16_cublaslt module): %s", e)
        return False

@functools.lru_cache(maxsize=256)
def _desc(name: str) -> torch.Tensor | None:
    if name == PREFIX:
        return None
    return torch.frombuffer(bytearray(bytes.fromhex(name[len(PREFIX) + 1:])), dtype=torch.uint8)

class LtGemm:

    def __init__(self, device: torch.device):
        self.ws = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self.fallbacks: dict[str, set[int]] = {}

    def algos(self, x: torch.Tensor, w: torch.Tensor, algo_m: int | None = None) -> list[str]:

        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
        buf = torch.empty(MAX_ALGOS * ALGO_BYTES, dtype=torch.uint8, device="cpu")
        n = module().mm_bf16_cublaslt_get_algos(x, w, None, out, self.ws, torch.cuda.current_blas_handle(), buf,
                                                int(algo_m or x.shape[0]))
        raw = buf[: n * ALGO_BYTES].numpy().tobytes()
        return [f"{PREFIX}:{raw[i * ALGO_BYTES:(i + 1) * ALGO_BYTES].hex()}" for i in range(n)]

    def run(self, x: torch.Tensor, w: torch.Tensor, name: str, out: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, bool]:

        m = x.shape[0]
        y = out if out is not None else torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
        if m == 0:
            return y, True
        used = module().mm_bf16_cublaslt_run_with_descriptor(x, w, None, y, self.ws, torch.cuda.current_blas_handle(),
                                                             _desc(name))
        return y, name == PREFIX or bool(used)

    def __call__(self, x: torch.Tensor, w: torch.Tensor, name: str, out: torch.Tensor | None = None) -> torch.Tensor:
        y, used = self.run(x, w, name, out)
        if not used:
            seen = self.fallbacks.setdefault(name, set())
            if not seen:
                logger.warning("q36 lm_head: cuBLASLt descriptor %s does not apply at %d rows; heuristic default ran",
                               short(name), x.shape[0])
            seen.add(x.shape[0])
        return y
