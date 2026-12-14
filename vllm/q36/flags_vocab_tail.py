# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _str(raw: str) -> str:
    return raw.strip()

LM_HEAD_CUTE = define(
    "VLLM_Q36_LM_HEAD_CUTE",
    'Configure lm head cute.',
)
LM_HEAD_CUTE_PDL = define(
    "VLLM_Q36_LM_HEAD_CUTE_PDL",
    "launch the CuTe DSL lm_head with programmatic dependent launch (q36: every launch; the kernel L2-prefetches the "
    "weight before its grid dependency wait)",
)
LM_HEAD_CUTE_TABLE = define(
    "VLLM_Q36_LM_HEAD_CUTE_TABLE",
    "override of the lm_head tactic table for A/B: comma-separated max_m:tactic entries (tactic = q36 name, e.g. "
    "256:cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn; 'lt' = cuBLASLt's heuristic default, 'lt:<128 hex "
    "digits>' = that cuBLASLt algorithm descriptor; max_m 0 = above the previous rows; 'stock' as the tactic keeps "
    "the stock F.linear for that band); 'q36': q36's BF16_SHIPPED; empty: the VR200-measured table "
    "(vllm/q36/vocab_tail/lm_head.py MEASURED_VR200) on a 212-SM GPU, else q36's BF16_SHIPPED",
    default="",
    parse=_str,
)
VERIFY_FOUR_LAUNCH = define(
    "VLLM_Q36_VERIFY_FOUR_LAUNCH",
    "native verifier (VLLM_Q36_SAMPLER) in q36's launch form: prep -> select -> pass -> finalize (q36k "
    "sample/select.rs verify), instead of the two-launch port (prep -> select with per-request atomics)",
)
VERIFY_FUSED_GATHER = define(
    "VLLM_Q36_VERIFY_FUSED_GATHER",
    "native verifier reads each logits row's draft token and position from the step's input_ids / positions itself "
    "(vLLM's gather_draft_sampled in-kernel, placeholder drafts of prefill steps included), one launch fewer per "
    "step; q36's verify reads the step's drafts directly",
)
DRAFT_HEAD_PIN = define(
    "VLLM_Q36_DRAFT_HEAD_PIN",
    'Configure draft head pin.',
)
DRAFT_HEAD_PIN_TABLE = define(
    "VLLM_Q36_DRAFT_HEAD_PIN_TABLE",
    "override of the pinned MXFP8 draft-head table: ';'-separated max_m=runner:tactic entries (runner: sm107, low_m, "
    "cutlass; tactic as printed by the bench; c7p / c7n: q36's CuTe DSL dense kernel with / without PDL, tactic = "
    "its config name, e.g. t256x64_c2x1_s1_i256); empty: the shipped VR200 table",
    default="",
    parse=_str,
)

DRAFT_HEAD_MX107 = define(
    "VLLM_Q36_DRAFT_HEAD_MX107",
    'Configure draft head mx107.',
)
DRAFT_HEAD_QUANT_FUSED = define(
    "VLLM_Q36_DRAFT_HEAD_QUANT_FUSED",
    "MXFP8 draft lm_head input quant in one q36 kernel (act_quant: BF16 -> e4m3 + E8M0 scales in the swizzled "
    "128x4 layout, PDL) instead of FlashInfer's mxfp8_quantize (q36 fuses the head's input quant into the MTP final "
    "combine_norm; the MTP layer's files are outside this package)",
)
