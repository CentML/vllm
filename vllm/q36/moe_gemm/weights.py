# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.q36.flags_moe_gemm import MXFP4_RTN

logger = init_logger(__name__)

def maybe_q36_mxfp4_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:

    if not MXFP4_RTN or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return None
    from vllm.q36.moe_gemm import ops

    if not ops.ensure():
        return None
    q, sf = ops.mxfp4_quantize(weight.contiguous())
    logger.info_once("VLLM_Q36_MXFP4_RTN: q36 MXFP4 expert quantizer active")
    return q, sf
