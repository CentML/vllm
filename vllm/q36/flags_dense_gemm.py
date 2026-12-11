# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

DENSE_LARGE = define(
    "VLLM_Q36_DENSE_LARGE",
    "q36 dense MXFP8 policy above 32 rows (q36k gemm/dense.rs select_mxfp8: tuned > shipped > heuristic): a pinned "
    "candidate per (n, k, side-stream cap, M band) on q36's 42-point grid among FlashInfer's SM107 CuTe DSL kernel "
    "(q36's 31 mx107 tactics, launched from vllm/q36/dense_gemm) and FlashInfer's CUTLASS MXFP8 GEMM, on the same "
    "weights and scales. Tuned at startup with VLLM_Q36_DENSE_TUNE (q36 margins, band-aware round 2, disk cache); "
    "else the shipped VR200 table (vllm/q36/dense_gemm/shipped_vr200.py), else FlashInfer's untuned SM107 pick. "
    "Needs VLLM_Q36_DENSE_SKINNY (the dense layers' wrapper)",
)
DENSE_LARGE_PDL = define(
    "VLLM_Q36_DENSE_LARGE_PDL",
    'Configure dense large pdl.',
)
DENSE_SIDE_CAP = define(
    "VLLM_Q36_DENSE_SIDE_CAP",
    "layers installed with a side-stream CTA cap (shared expert gate_up / down, VLLM_Q36_SIDE_GEMM_MAX_CTAS) above "
    "32 rows: 1 = q36's rule (q36k autotune.rs:107-134, --side-gemm-max-ctas 32): tuned only among candidates whose "
    "grid is at most max(cap, the least grid of any candidate); 2 = strict: also persistent CuTe DSL tactics compiled "
    "with the cap as their grid bound, so every pick launches at most cap CTAs at every row count; 0 = uncapped above "
    "32 rows (stock)",
    default=0, parse=lambda raw: int(raw.strip() or 0),
)
DENSE_CUTLASS = define(
    "VLLM_Q36_DENSE_CUTLASS",
    "FlashInfer's CUTLASS MXFP8 GEMM (32 configs, PDL) as candidates of VLLM_Q36_DENSE_LARGE besides the CuTe DSL "
    "tactics. Off: every pick is the CuTe DSL SM107 kernel, bitwise equal to the stock call (same kernel, same "
    "K order); CUTLASS sums in another order (rel. diff ~1e-5) and wins only at a few bands (out_proj / o_proj at "
    "513-768 rows on VR200)",
)
DENSE_TRTLLM = define(
    "VLLM_Q36_DENSE_TRTLLM",
    'Configure dense trtllm.',
)
WARMUP_MAX_SEQS = define(
    "VLLM_Q36_WARMUP_MAX_SEQS",
    "serving warm-up (VLLM_Q36_SERVING_WARMUP): mixed-step decode counts up to max_num_seqs - 1 (224, 255 at "
    "max_num_seqs 256) instead of stopping at 192, so nothing loads lazily at 193-256 decoders",
)

LOWB_DENSE = define(
    "VLLM_Q36_LOWB_DENSE",
    'Configure lowb dense.',
    default=0, parse=lambda raw: int(raw.strip() or 0),
)

LOWB_R8C4 = define(
    "VLLM_Q36_LOWB_R8C4",
    'Configure lowb r8c4.',
)
LOWB_Q36_PICKS = define(
    "VLLM_Q36_LOWB_Q36_PICKS",
    'Configure lowb q36 picks.',
)
