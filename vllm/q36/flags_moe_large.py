# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

MOE_LARGE = define(
    "VLLM_Q36_MOE_LARGE",
    "q36 MoE path above 768 rows (q36 route_logits): BF16 router GEMM, then top-8 + MXFP8 of x + permutation "
    "(route_logits), the FlashInfer expert body (one workspace shared by the large-T bodies) and the deferred combine "
    "into the next norm, instead of the stock MoE block. Value = largest call it takes (1 = max_num_batched_tokens); "
    "0 = stock above 768 rows. Needs VLLM_Q36_MOE_ROUTER",
    default=0, parse=_int,
)
MOE_MXFP8_FINALIZED = define(
    "VLLM_Q36_MOE_MXFP8_FINALIZED",
    "unfolded MXFP8 (MTP) MoE calls: the combine reads the expert body's finalized routed sum (FlashInfer 0.7.6 "
    "always finalizes MXFP8 bodies) instead of the FC2 rows, so the finalize is no longer computed for nothing "
    "(same bits: one routed row per token, weight 1)",
)
MOE_SHIPPED = define(
    "VLLM_Q36_MOE_SHIPPED",
    "MoE body tactic table shipped in vllm/q36/moe_gemm/tables (tuned on VR200 with the q36 search, grid up to "
    "VLLM_Q36_MOE_LARGE rows) when the disk cache has no table for the format: no tuning at engine start",
)
