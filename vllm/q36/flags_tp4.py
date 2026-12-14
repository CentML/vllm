# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip())

TP4_COMM = define(
    "VLLM_Q36_TP4_COMM",
    "TP4 fence-free Lamport NVLink peer channels (one-shot + two-shot bulk) fused into mixer add-RMSNorm+MXFP8, "
    "MoE combine+add-RMSNorm+MXFP8, skinny MXFP8 epilogue push, and pushed RouterNorm (active only at tp_size == 4)",
)
TP4_PUSH = define(
    "VLLM_Q36_TP4_PUSH",
    "TP4 skinny MXFP8 output-projection (out_proj / o_proj) epilogue Lamport push at T <= 32 (needs VLLM_Q36_TP4_COMM)",
    default=True,
)
TP4_BULK_MIN_T = define(
    "VLLM_Q36_TP4_BULK_MIN_T",
    "row threshold for two-shot bulk Lamport all-reduce instead of one-shot (q36 Q36_TP_BULK_MIN_T default 512; 0=off)",
    default=512,
    parse=_int,
)
TP4_FC2_PUSH = define(
    "VLLM_Q36_TP4_FC2_PUSH",
    "TP4 4-in-1 fused MoE FC2 + combine + Lamport all-reduce + add-RMSNorm + MXFP8 kernel (fc2_push.cu) for folded "
    "decode MoE calls up to VLLM_Q36_TP4_FC2_PUSH_MAX_T rows (needs VLLM_Q36_TP4_COMM and VLLM_Q36_TP4_MOE)",
)
TP4_FC2_PUSH_MAX_T = define(
    "VLLM_Q36_TP4_FC2_PUSH_MAX_T",
    "max rows for TP4 4-in-1 fc2_push kernel (q36 Q36_MOE_PUSH_MAX_T default 8; hardware cap 16 MXFP4 / 9 MXFP8)",
    default=8,
    parse=_int,
)
TP4_GDN = define(
    "VLLM_Q36_TP4_GDN",
    "TP4 sharded q36 GDN 0.3.0 decode kernels (4 K / 8 V heads, conv 2048, BA 16, in-kernel BA fold & MXFP8 out)",
)
TP4_ATTN = define(
    "VLLM_Q36_TP4_ATTN",
    "TP4 sharded q36 attention kernels (4 Q / 1 KV head: attn_prep, attn_gate_quant, MTP KV4 decode, splits_1kv "
    "split policy, and eighth-octave attn_kv_bound whole-step graph key)",
)
TP4_ATTN_KV_BOUND = define(
    "VLLM_Q36_TP4_ATTN_KV_BOUND",
    "TP4 eighth-octave KV bound bucket in decode attention plan and whole-step graph key (q36 --attn-kv-bound)",
    default=True,
)
TP4_MOE = define(
    "VLLM_Q36_TP4_MOE",
    "TP4 sharded q36 MoE (INTER=128/rank, always-folded shared expert at small T), TP4 dense MXFP8/BF16 skinny GEMMs, "
    "and replicated embed_tokens (eliminates 6 embedding all-reduces/step and enables embed_norm_quant / mtp_prep)",
)
TP4_SAMPLER = define(
    "VLLM_Q36_TP4_SAMPLER",
    "TP4 vocab-parallel local LM head (62,080 cols/rank: BF16 target + NVFP4/MXFP8 draft) with in-graph Lamport "
    "sample::verify_tp / draft_tp / argmax_tp (zero NCCL logits gather/broadcast)",
)
TP4_STEADY_BURST = define(
    "VLLM_Q36_TP4_STEADY_BURST",
    "TP4 synchronized 4-worker GIL-released C++ steady-state decode burst over whole-step CUDA graphs",
)
