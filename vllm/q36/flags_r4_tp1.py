# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

SKINNY_EARLY_PDL = define(
    "VLLM_Q36_SKINNY_EARLY_PDL",
    "dense skinny MXFP8 GEMM (extensions/q36_ops/csrc/moe-gemm/mxfp8_skinny.cu: GDN in_proj / out_proj, attention "
    "qkv / o_proj, shared expert at <= 32 rows) triggers its PDL dependents right after griddepcontrol.wait instead "
    "of after staging the activations (q36 omp/tp4 11a6931). The one-wave grid is resident and the dependents still "
    "wait for its completion before reading its output, so their pre-wait weight loads overlap this GEMM's weight "
    "stream. Scheduling only: bitwise the same outputs. Read by the q36_ops launcher (getenv) once per process; TP1 "
    "and TP4",
)
EMBED_NORM_TP4 = define(
    "VLLM_Q36_EMBED_NORM_TP4",
    "TP4 decode entry (C4-DIAG item 7; vllm/q36/moe_gemm/moe.py embed_norm_fused): with VLLM_Q36_EMBED_NORM_QUANT and "
    "the replicated TP4 embedding, layer 0's embedding + Gemma RMSNorm + MXFP8 quant run as the one fused kernel as at "
    "TP1, instead of the stock embedding gather (indexSelectSmallIndex) + add_rmsnorm_quant that TP4 ran because its "
    "input_layernorm carries reduce_inputs (layer 0's input has no residual and is never reduced). Bitwise the same "
    "outputs. No effect at TP1",
)
MOE_ROUTER_NW8_BAND = define(
    "VLLM_Q36_MOE_ROUTER_NW8_BAND",
    "router_topk at 129..176 rows (the verify step of 22..29 decoders) and 321..352 rows (54..58 decoders, or mixed "
    "steps of that size): tt16_cl16_nw8 (16-token tiles on 16-CTA clusters, with the PDL rider) instead of stock "
    "tt8_cl16_nw8 (17..22 clusters, two waves) / tt16_cl8_nw8 (no rider). Same 8-warp K split as both, so bitwise the "
    "same logits, top-k and routing (unlike VLLM_Q36_MOE_ROUTER_NW16_BAND's tt16_cl8_nw16, whose 16-warp split "
    "changes the fp32 summation order: not bitwise in the TP1 agreement). Bands by design / synthetic benchmark: "
    "stock tt8_cl16_nw8 with more than 16 tiles; tt16_cl16_nw8 up to 22 clusters (352 rows), slower from 23; takes "
    "precedence over NW16_BAND there",
)
