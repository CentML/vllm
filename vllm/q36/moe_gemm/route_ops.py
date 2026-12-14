# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

def available() -> bool:
    from vllm.q36.moe_gemm import ops

    return ops.ensure() and hasattr(torch.ops.q36_ops, "moe_router_rider")

def set_rider(on: bool) -> bool:

    return bool(torch.ops.q36_ops.moe_router_rider(bool(on)))

def set_cl16_384(on: bool) -> bool:

    return bool(torch.ops.q36_ops.moe_router_cl16_384(bool(on)))

def set_nw8_band(on: bool) -> bool:

    return bool(torch.ops.q36_ops.moe_router_nw8_band(bool(on)))

def set_nw16_band(on: bool) -> bool:

    return bool(torch.ops.q36_ops.moe_router_nw16_band(bool(on)))

@functools.cache
def apply_flags() -> bool:

    from vllm.q36 import flags_moe_gemm as F

    applied = False
    if bool(F.MOE_ROUTER_RIDER):
        if not available():
            logger.warning_once("q36 lowb-moe: VLLM_Q36_MOE_ROUTER_RIDER set but moe_router_rider is not in q36_ops")
        else:
            set_rider(True)
            logger.info_once("q36 lowb-moe: router kernels with the PDL rider (VLLM_Q36_MOE_ROUTER_RIDER)")
            applied = True
    from vllm.q36 import flags_r4_tp1 as R4T

    if bool(R4T.MOE_ROUTER_NW8_BAND):
        from vllm.q36.moe_gemm import ops

        if not (ops.ensure() and hasattr(torch.ops.q36_ops, "moe_router_nw8_band")):
            logger.warning_once("q36 moe: VLLM_Q36_MOE_ROUTER_NW8_BAND set but moe_router_nw8_band is not in q36_ops")
        else:
            set_nw8_band(True)
            logger.info_once("q36 moe: router_topk tt16_cl16_nw8 at 129..176 rows (VLLM_Q36_MOE_ROUTER_NW8_BAND)")
            applied = True
    if bool(F.MOE_ROUTER_NW16_BAND):
        from vllm.q36.moe_gemm import ops

        if not (ops.ensure() and hasattr(torch.ops.q36_ops, "moe_router_nw16_band")):
            logger.warning_once(
                "q36 port-kern: VLLM_Q36_MOE_ROUTER_NW16_BAND set but moe_router_nw16_band is not in q36_ops"
            )
        else:
            set_nw16_band(True)
            logger.info_once("q36 port-kern: router_topk tt16_cl8_nw16 band 129..400 (VLLM_Q36_MOE_ROUTER_NW16_BAND)")
            applied = True
    elif bool(F.MOE_ROUTER_CL16_384):
        from vllm.q36.moe_gemm import ops

        if not (ops.ensure() and hasattr(torch.ops.q36_ops, "moe_router_cl16_384")):
            logger.warning_once(
                "q36 port-kern: VLLM_Q36_MOE_ROUTER_CL16_384 set but moe_router_cl16_384 is not in q36_ops"
            )
        else:
            set_cl16_384(True)
            logger.info_once("q36 port-kern: router_topk CL=16 extended to <=384 rows (VLLM_Q36_MOE_ROUTER_CL16_384)")
            applied = True
    return applied
