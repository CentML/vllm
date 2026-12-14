# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

QUANT = define(
    "VLLM_Q36_QUANT",
    "q36 numerics layout when no --quantization is given: online MXFP8 dense linears (qkvz, out_proj, qkv, o_proj, "
    "shared expert), MXFP4 target routed experts with MXFP8 activations, MXFP8 MTP routed experts; BF16 router "
    "gate, shared-expert gate, in_proj_ba, mtp.fc, lm_head",
)
MXFP4_RTN = define(
    "VLLM_Q36_MXFP4_RTN",
    "q36's MXFP4 expert quantizer (per 32-block the better of two E8M0 scales by squared error) instead of "
    "vLLM's mxfp4_quantize",
)
DENSE_SKINNY = define(
    "VLLM_Q36_DENSE_SKINNY",
    "q36 weight-streaming MXFP8 GEMM for dense MXFP8 linears at M <= 32 with q36's tactic policy (only skinny "
    "tactics at M <= 8; tuned among skinny and stock tactics at 9..32)",
)
DENSE_TUNE = define(
    "VLLM_Q36_DENSE_TUNE",
    "startup autotune of the dense MXFP8 tactic at 9..32 rows (skinny tactics vs stock; q36 margins, band-lo "
    "round), cached on disk",
)
NORM_QUANT = define(
    "VLLM_Q36_NORM_QUANT",
    "q36 MXFP8 producers: add + Gemma RMSNorm + MXFP8 quant for the dense GEMM after a norm, SiLU-mul + MXFP8 for "
    "the shared expert down_proj",
)
MOE_ROUTER = define(
    "VLLM_Q36_MOE_ROUTER",
    "q36 MoE routing: one-cluster router_route (router GEMM + top-8 + MXFP8 x + permutation) at T <= 32, fused "
    "router_topk + route_permute at 33..768, FlashInfer routing above; the stock gate GEMM does not run",
)
MOE_COMBINE = define(
    "VLLM_Q36_MOE_COMBINE",
    "q36 MoE combine: FC2 finalize + shared-expert gate + residual + next Gemma norm + MXFP8 quant for the next "
    "GEMM in one kernel (persistent ring from 512 rows); needs VLLM_Q36_MOE_ROUTER",
)
MOE_SHARED_FOLD = define(
    "VLLM_Q36_MOE_SHARED_FOLD",
    "shared expert as routed expert 257 (MXFP4 copy in MXFP4 layers, MXFP8 in the MTP layer) in MoE calls of at "
    "most VLLM_Q36_MOE_SHARED_FOLD_MAX_T rows; needs VLLM_Q36_MOE_ROUTER",
)
MOE_SHARED_FOLD_MAX_T = define(
    "VLLM_Q36_MOE_SHARED_FOLD_MAX_T",
    "rows up to which the shared expert is folded (q36 --shared-fold-max-t); 0 = q36's default, 12",
    default=0, parse=_int,
)

def shared_fold_max_t() -> int:
    return int(MOE_SHARED_FOLD_MAX_T.get()) or 12

SIDE_GEMM_MAX_CTAS = define(
    "VLLM_Q36_SIDE_GEMM_MAX_CTAS",
    "unfolded MoE calls: shared expert on a side stream with GEMM tactics of at most this many CTAs (q36 "
    "--side-gemm-max-ctas 32); 0 = stock placement",
    default=0, parse=_int,
)
EXPERT_PREFETCH = define(
    "VLLM_Q36_EXPERT_PREFETCH",
    "folded MXFP4 MoE calls of 4..32 rows: side-stream L2 prefetch of the FC1 weights of the experts the layer "
    "used last time, forked after the mixer kernels (q36 --expert-prefetch-min-t 4)",
)
WEIGHT_PREFETCH = define(
    "VLLM_Q36_WEIGHT_PREFETCH",
    "calls of 24..90 rows: side-stream L2 prefetch of out_proj / o_proj MXFP8 weights during the mixer",
)
MOE_TUNE = define(
    "VLLM_Q36_MOE_TUNE",
    "startup autotune of the routed-expert body tactic (tile, config) on q36's token grid up to 768 rows with skewed "
    "routing (q36 tune_point search: tiles, then FC1 / FC2 sweeps), cached on disk",
)
BF16_SKINNY = define(
    "VLLM_Q36_BF16_SKINNY",
    "q36 skinny BF16 GEMM for in_proj_ba and mtp.fc at <= 24 rows (q36 BA_SKINNY_MAX_T / MTP_FC_SKINNY_MAX_T)",
)
PDL = define(
    "VLLM_Q36_MOE_GEMM_PDL",
    "launch the moe-gemm q36 kernels (and the FlashInfer expert body they feed) with programmatic dependent launch",
)

LOWB_PAD = define(
    "VLLM_Q36_LOWB_PAD",
    "MXFP8 producers (add_rmsnorm_quant, act_quant, MoE combine + norm; row kernels): zero the R128c4 scale padding "
    "(rows m .. 128) with 32-bit stores spread over every CTA instead of byte stores in one extra CTA; same bytes "
    "written. Read by the q36_ops kernels' launchers (getenv) once per process",
)

MOE_ROUTER_RIDER = define(
    "VLLM_Q36_MOE_ROUTER_RIDER",
    'Configure moe router rider.',
)

MOE_ROUTER_CL16_384 = define(
    "VLLM_Q36_MOE_ROUTER_CL16_384",
    "keep router_topk on tt8_cl16_nw8 up to 384 rows (stock switches to tt16_cl8_nw16 at 177 and disables the PDL "
    "rider above 320); bitwise routing, keeps PDL rider active through 384 rows",
)
MOE_ROUTER_NW16_BAND = define(
    "VLLM_Q36_MOE_ROUTER_NW16_BAND",
    'Configure moe router nw16 band.',
)
MOE_COMBINE_RING_MIN_M = define(
    "VLLM_Q36_MOE_COMBINE_RING_MIN_M",
    "minimum token rows for moe_combine_norm_ring_kernel (persistent cp.async ring); 0 = stock 512. Read once per "
    "process by q36_ops::moe_combine",
    default=0,
    parse=_int,
)
LOWB_SKINNY_PIN = define(
    "VLLM_Q36_LOWB_SKINNY_PIN",
    'Configure lowb skinny pin.',
)

MOE_MXFP8_NOFIN = define(
    "VLLM_Q36_MOE_MXFP8_NOFIN",
    'Configure moe mxfp8 nofin.',
)
MOE_PREFETCH_ORDER = define(
    "VLLM_Q36_MOE_PREFETCH_ORDER",
    'Configure moe prefetch order.',
)
MTP_PREP_PDL = define(
    "VLLM_Q36_MTP_PREP_PDL",
    'Configure mtp prep pdl.',
)
MOE_COMBINE_Q36 = define(
    "VLLM_Q36_MOE_COMBINE_Q36",
    'Configure moe combine q36.',
)

MOE_ROUTER_NORM = define(
    "VLLM_Q36_MOE_ROUTER_NORM",
    "fuse post-mixer add + Gemma RMSNorm into the small-T folded router + routing kernel (router_route_norm_kernel, "
    "T <= 16, TP1): eliminates 40 target + 5 MTP norm launches at B=1..2 (and 5 MTP launches at B=3..12); bitwise "
    "identical residual, xn2 and routing. Needs VLLM_Q36_MOE_ROUTER and VLLM_Q36_MOE_SHARED_FOLD",
)
EMBED_NORM_QUANT = define(
    "VLLM_Q36_EMBED_NORM_QUANT",
    "fuse target model vocab embedding + layer-0 Gemma RMSNorm + MXFP8 activation quant into one launch "
    "(embed_rmsnorm_quant_kernel, T < 1024, TP1); bitwise identical residual, xn and MXFP8 input",
)
