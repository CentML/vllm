# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.q36.mtp_sampler import ops

logger = init_logger(__name__)

def _q36_head_from_norm() -> bool:
    from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

    return mtp_tail2_flags()[3]

class MxFp8Head:

    def __init__(self, weight: torch.Tensor, backend: str = "cute-dsl", *, quant_fused: bool = False, pin=None):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

        self._quant = mxfp8_e4m3_quantize
        n, k = weight.shape
        assert k % 128 == 0 and n % 128 == 0, "MXFP8 draft head needs n, k multiples of 128"
        self.n, self.k = n, k
        self.backend = backend
        self.w_q, self.w_sf = mxfp8_e4m3_quantize(weight.contiguous(), is_sf_swizzled_layout=True)
        self.w_t = self.w_q.t()
        self.act_quant = None
        if quant_fused:
            from vllm.q36.moe_gemm import ops as mg

            if mg.ensure():
                self.act_quant = mg.act_quant
            else:
                logger.warning("q36 draft head fused quant: moe-gemm q36_ops not built; FlashInfer quant kept")
        self.pin = pin

    def quant(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        if self.act_quant is not None and _q36_head_from_norm():
            from vllm.q36.mtp_tail2.head import take

            got = take(x, self.k)
            if got is not None:
                return got

        x = x.contiguous()
        if self.act_quant is not None:
            return self.act_quant(x, self.k, pdl=True)
        return self._quant(x, is_sf_swizzled_layout=True)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.utils.flashinfer import mm_mxfp8

        a_q, a_sf = self.quant(x)
        if self.pin is not None and self.pin.entry(x.shape[0]) is not None:
            return self.pin(a_q, self.w_t, a_sf, self.w_sf)
        return mm_mxfp8(a_q, self.w_t, a_sf, self.w_sf, out_dtype=torch.bfloat16, backend=self.backend)

class Nvfp4Head:

    def __init__(self, weight: torch.Tensor):
        assert ops.ensure(required=True)
        self.n, self.k = weight.shape
        self.wq, self.wsf, self.rs = ops.nvfp4_head_prep(weight.contiguous())

    def __call__(self, x: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        if rows is not None:
            return ops.nvfp4_head_rows(x, rows, self.wq, self.wsf, self.rs, pdl=True)
        return ops.nvfp4_head(x.contiguous(), self.wq, self.wsf, self.rs, pdl=True)

class CompositeDraftHead:

    def __init__(
        self,
        weight: torch.Tensor,
        fallback: Callable[[torch.Tensor], torch.Tensor],
        *,
        nvfp4_max_m: int = 0,
        mxfp8_max_m: int = 0,
        mxfp8_backend: str = "cute-dsl",
        mxfp8_quant_fused: bool = False,
        mxfp8_pin=None,
    ):
        assert weight.dtype == torch.bfloat16 and weight.dim() == 2
        self.fallback = fallback
        self.nvfp4_max_m = min(max(nvfp4_max_m, 0), ops.NVFP4_HEAD_MAX_M)
        self.mxfp8_max_m = max(mxfp8_max_m, 0)
        self.nvfp4 = Nvfp4Head(weight) if self.nvfp4_max_m > 0 else None
        self.mxfp8 = None
        if self.mxfp8_max_m > self.nvfp4_max_m:
            self.mxfp8 = MxFp8Head(weight, mxfp8_backend, quant_fused=mxfp8_quant_fused, pin=mxfp8_pin)
            if self.mxfp8.act_quant is not None and _q36_head_from_norm():
                from vllm.q36.mtp_tail2.head import register_head

                register_head(self.nvfp4_max_m, self.mxfp8_max_m)
        self.vocab = weight.shape[0]
        logger.info(
            "q36 draft lm_head: NVFP4 for draft passes of <= %d rows, MXFP8 (%s) for <= %d rows, BF16 above",
            self.nvfp4_max_m,
            mxfp8_backend if self.mxfp8 is not None else "off",
            self.mxfp8_max_m if self.mxfp8 is not None else self.nvfp4_max_m,
        )

    def path(self, m: int) -> str:
        if self.nvfp4 is not None and 0 < m <= self.nvfp4_max_m:
            return "nvfp4"
        if self.mxfp8 is not None and 0 < m <= self.mxfp8_max_m:
            return "mxfp8"
        return "bf16"

    def __call__(self, hidden: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        if rows is not None:
            if self.path(rows.shape[0]) == "nvfp4" and hidden.stride(-1) == 1 and hidden.stride(0) % 2 == 0:
                assert self.nvfp4 is not None
                return self.nvfp4(hidden, rows)
            hidden = hidden[rows]
        p = self.path(hidden.shape[0])
        if p == "nvfp4":
            assert self.nvfp4 is not None
            return self.nvfp4(hidden)
        if p == "mxfp8":
            assert self.mxfp8 is not None
            return self.mxfp8(hidden)
        return self.fallback(hidden)

def head_weight(lm_head: torch.nn.Module) -> torch.Tensor | None:

    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.dim() != 2:
        return None
    vocab = getattr(lm_head, "org_vocab_size", None) or getattr(lm_head, "num_embeddings", w.shape[0])
    return w[: min(int(vocab), w.shape[0])]
