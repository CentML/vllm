# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

GDN_DECODE = define(
    "VLLM_Q36_GDN_DECODE",
    "q36 ReplaySSM GDN decode for spec-decode rows (persistent kernel; ring + counters per request, conv + gated "
    "norm fused, commit folded into the next decode, end-of-step publish / boundary commit)",
)
GDN_SMALL = define(
    "VLLM_Q36_GDN_SMALL",
    "decode-only batches of <= VLLM_Q36_GDN_SMALL_MAX sequences run the 8-CTA cluster small kernel",
)
GDN_SMALL_MAX = define(
    "VLLM_Q36_GDN_SMALL_MAX",
    "small-kernel bound (0: q36's SM-count rule, ceil((SMs - 96) / 64) capped at the one-wave bound; VR200: 2)",
    default=0,
    parse=_int,
)
GDN_BA_FOLD = define(
    "VLLM_Q36_GDN_BA_FOLD",
    "decode-only batches of <= VLLM_Q36_GDN_FOLD_MAX sequences form in_proj_ba inside the decode (no ba GEMM)",
)
GDN_FOLD_MAX = define(
    "VLLM_Q36_GDN_FOLD_MAX",
    "in_proj_ba fold bound (0: q36's one-wave rule, floor(2 SMs / 16) capped at 26)",
    default=0,
    parse=_int,
)
GDN_PDL = define("VLLM_Q36_GDN_PDL", "launch the q36 GDN decode / commit kernels with PDL")
GDN_PREFETCH = define(
    "VLLM_Q36_GDN_PREFETCH",
    "small decode batches: L2 prefetch of the next GDN layer's state, ring, w_ba and params on a side stream, "
    "forked after the decode (layer 0: before its qkvz GEMM), joined after out_proj; captured inside FULL decode graphs",
)
GDN_MIXED_FORK = define(
    "VLLM_Q36_GDN_MIXED_FORK",
    "mixed steps: the GDN prefill rows run on a high-priority side stream beside the q36 decode of the spec rows, "
    "which starts after the prefill's conv (q36 Fwd::gdn pf stream, joined before out_proj)",
)
GDN_NO_SPEC_BLOCKS = define(
    "VLLM_Q36_GDN_NO_SPEC_BLOCKS",
    "one mamba state slot per request (q36): no per-draft state blocks (requires VLLM_Q36_GDN_DECODE)",
)
GDN_MXFP8_OUT = define(
    "VLLM_Q36_GDN_MXFP8_OUT",
    "the decode's gated norm writes out_proj's MXFP8 input directly when out_proj takes MXFP8 (moe-gemm area)",
)

GDN_PF_LATE = define(
    "VLLM_Q36_GDN_PF_LATE",
    "with VLLM_Q36_GDN_PREFETCH: the GDN state prefetch goes on the MoE side stream (q36 fork_side, behind the expert "
    "prefetch) and is joined by the layer's MoE (q36 Fwd::gdn / moe), instead of a separate stream joined right after "
    "out_proj (where the residual norm waited for it); needs the q36 MoE (VLLM_Q36_MOE_ROUTER), else the old placement",
)
GDN_MX_LOWB = define(
    "VLLM_Q36_GDN_MX_LOWB",
    'Configure gdn mx lowb.',
)
GDN_MX_LATE_TRIGGER = define(
    "VLLM_Q36_GDN_MX_LATE_TRIGGER",
    "with VLLM_Q36_GDN_MX_LOWB: the persistent decode writing MXFP8 at <= 32 rows triggers its PDL dependents from "
    "each CTA's last output stage instead of right after its wait (1: when out_proj there is the skinny kernel, 2: "
    "always); off by default (the chain microbench showed no skinny penalty with the early trigger)",
    default=0,
    parse=_int,
)
GDN_ADVANCE_SIDE = define(
    "VLLM_Q36_GDN_ADVANCE_SIDE",
    "decode-only steps (FULL graphs / eager): the end-of-step ring advance after the last GDN layer runs on the MoE "
    "side stream (joined by that layer's MoE; read again only by the end-of-step publish), off the critical path; "
    "needs the q36 MoE (VLLM_Q36_MOE_ROUTER)",
)
GDN_PRECOPY_GROUP = define(
    "VLLM_Q36_GDN_PRECOPY_GROUP",
    "align pre-copy before the forward: one program per this many requests (rounded up to a power of two; vector "
    "check, copies only for requests crossing a block boundary) instead of one per request (0 / 1: per request)",
    default=0,
    parse=_int,
)
