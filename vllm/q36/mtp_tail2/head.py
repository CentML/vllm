# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

logger = init_logger(__name__)

_STASH: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None]

_RANGE: list[tuple[int, int] | None] = [None]
STATS = {"stashed": 0, "taken": 0, "missed": 0, "stale": 0}

_SEQ = [0]
_STASH_SEQ = [-1]

def begin_model_call() -> None:

    _SEQ[0] += 1

def enabled() -> bool:
    return mtp_tail2_flags()[3]

def register_head(nvfp4_max_m: int, mxfp8_max_m: int) -> None:

    _RANGE[0] = (int(nvfp4_max_m), int(mxfp8_max_m))

def _wants(rows: int) -> bool:
    r = _RANGE[0]

    return r is not None and rows > r[0] and r[0] < r[1]

def final_norm(norm: Any, x: Any, residual: torch.Tensor) -> torch.Tensor | None:

    if not enabled():
        return None
    from vllm.q36.moe_gemm import moe as _moe
    from vllm.q36.moe_gemm import ops as _mops

    if not isinstance(x, _moe.Q36MoeOut) or not _wants(int(x.m)):
        return None

    q, sf, y = x.combine_norm(residual, norm, _moe.HIDDEN, True, layout=_mops.SF_R128C4)
    _STASH[0] = (y, q, sf)
    _STASH_SEQ[0] = _SEQ[0]
    STATS["stashed"] += 1
    if STATS["stashed"] == 1:
        logger.info("q36 MTP head-from-norm: final combine_norm writes the MXFP8 head input (%d rows)", int(x.m))
    return y

def take(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor] | None:

    st = _STASH[0]
    if st is None:
        return None
    _STASH[0] = None
    y, q, sf = st
    if _STASH_SEQ[0] != _SEQ[0]:
        STATS["stale"] += 1
        return None
    m = x.shape[0]
    prefix = (
        x.dim() == 2
        and x.shape[1] == y.shape[1] == k
        and m <= y.shape[0]
        and x.dtype == y.dtype
        and x.device == y.device
        and x.data_ptr() == y.data_ptr()
        and x.stride() == y.stride()
    )
    if not prefix:
        STATS["missed"] += 1
        if STATS["missed"] <= 3:
            logger.info("q36 MTP head-from-norm: head input %s %s stride %s ptr %#x is not the stashed MTP output %s "
                        "stride %s ptr %#x; act_quant kept for it", tuple(x.shape), x.dtype, x.stride(), x.data_ptr(),
                        tuple(y.shape), y.stride(), y.data_ptr())
        return None
    from vllm.q36.moe_gemm.ops import r128_sf_bytes

    STATS["taken"] += 1
    if STATS["taken"] == 1:
        logger.info("q36 MTP head-from-norm: draft head takes combine_norm's MXFP8 rows (%d of %d)", m, y.shape[0])
    if m == y.shape[0]:
        return q, sf
    return q[:m], sf[: r128_sf_bytes(m, k)]
