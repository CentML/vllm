# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

SAMPLER = define(
    "VLLM_Q36_SAMPLER",
    "q36 native MTP sampler: drafts sampled from the request's processed distribution (presence/repetition "
    "penalties incl. earlier drafts, temperature, top-k capped at 32, top-p) with a sparse law cache, verified by the "
    "fused exact speculative verifier (penalties, temperature, top-k/top-p, accept/reject, residual sample)",
)
SAMPLER_PDL = define(
    "VLLM_Q36_SAMPLER_PDL",
    "launch the native sampler's kernels with programmatic dependent launch (q36 launches every sampler kernel with "
    "PDL; each waits before touching its predecessor's output and reads only older data before the wait)",
)
DRAFT_SAMPLING = define(
    "VLLM_Q36_DRAFT_SAMPLING",
    "draft law of the native sampler (q36 --draft-sampling): probabilistic = requests with T > 0 and top-k draw "
    "from their processed distribution (top-k <= 32); greedy = argmax of the penalized MTP logits for every request "
    "(one-hot law); empty: probabilistic (q36's default)",
    default="",
    parse=lambda raw: {"": "", "probabilistic": "probabilistic", "greedy": "greedy"}[raw.strip()],
)
DRAFT_HEAD_NVFP4 = define(
    "VLLM_Q36_DRAFT_HEAD_NVFP4",
    "NVFP4 copy of the lm_head (e2m1, e4m3 per 16, fp32 per-row scale) for MTP draft passes over <= "
    "VLLM_Q36_DRAFT_HEAD_NVFP4_MAX_M rows (q36 gemm::nvfp4_head, own mma.sync kernel; launched with PDL as q36 does, "
    "independent of VLLM_Q36_SAMPLER_PDL; TP1 only)",
)
DRAFT_HEAD_NVFP4_MAX_M = define(
    "VLLM_Q36_DRAFT_HEAD_NVFP4_MAX_M",
    "largest draft pass (rows) served by the NVFP4 draft head (q36 --draft-lm-head-fp4-max-m; <= 32; 0: q36's 8)",
    default=0,
    parse=_int,
)
DRAFT_HEAD_MXFP8 = define(
    "VLLM_Q36_DRAFT_HEAD_MXFP8",
    "MXFP8 copy of the lm_head (e4m3, E8M0 per 32) for MTP draft passes above the NVFP4 range up to "
    "VLLM_Q36_DRAFT_HEAD_MXFP8_MAX_M rows (FlashInfer mm_mxfp8)",
)
DRAFT_HEAD_MXFP8_MAX_M = define(
    "VLLM_Q36_DRAFT_HEAD_MXFP8_MAX_M",
    "largest draft pass (rows) served by the MXFP8 draft head (q36 --draft-lm-head-mxfp8-max-m; 0: 256)",
    default=0,
    parse=_int,
)
DRAFT_HEAD_MXFP8_BACKEND = define(
    "VLLM_Q36_DRAFT_HEAD_MXFP8_BACKEND",
    "FlashInfer mm_mxfp8 backend of the MXFP8 draft head (empty: cute-dsl, fastest at 9-256 rows on VR200; cutlass, "
    "cudnn)",
    default="",
    parse=lambda raw: raw.strip(),
)
DRAFT_PREFILL_PRUNE = define(
    "VLLM_Q36_DRAFT_PREFILL_PRUNE",
    "first MTP pass: write MTP-layer KV for every row, run attention / o_proj / MoE / norms only for each "
    "request's sampled row (q36 mtp_first)",
)
MTP_SHARED_FOLD = define(
    "VLLM_Q36_MTP_SHARED_FOLD",
    "fold the MTP layer's shared expert into its routed-expert call (slot num_experts) in calls of <= "
    "VLLM_Q36_MTP_SHARED_FOLD_MAX_T rows, through the moe-gemm area's fold (vllm.q36.moe_gemm.mtp)",
)
MTP_SHARED_FOLD_MAX_T = define(
    "VLLM_Q36_MTP_SHARED_FOLD_MAX_T",
    "draft MoE calls of at most this many rows fold the shared expert (q36 --shared-fold-max-t; 0: 12)",
    default=0,
    parse=_int,
)
SAMPLER_LOWB_SELECT = define(
    "VLLM_Q36_SAMPLER_LOWB_SELECT",
    "1-CTA/SM zero-spill select_kernel<true,1> (kWarpSubBatch=64, 2 barriers, 155 regs matching q36 8e9fa7b3) "
    "for draft at <= SMs rows, select_kernel<false,1> for verify at <= SMs CTAs, and verify prep spl=1 at <= 32 rows; "
    "bitwise identical outputs. Read once per process by q36_ops::mtp_sample_{draft,verify}",
)

def nvfp4_max_m() -> int:
    return DRAFT_HEAD_NVFP4_MAX_M.get() or 8

def mxfp8_max_m() -> int:
    return MXFP8_MAX_M_DEFAULT if not DRAFT_HEAD_MXFP8_MAX_M.get() else DRAFT_HEAD_MXFP8_MAX_M.get()

def mxfp8_backend() -> str:
    return DRAFT_HEAD_MXFP8_BACKEND.get() or "cute-dsl"

def draft_sampling() -> str:
    return DRAFT_SAMPLING.get() or "probabilistic"

def shared_fold_max_t() -> int:
    return MTP_SHARED_FOLD_MAX_T.get() or 12

MXFP8_MAX_M_DEFAULT = 256
