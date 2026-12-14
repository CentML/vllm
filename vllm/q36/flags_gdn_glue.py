# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

GDN_BA_OVERLAP = define(
    "VLLM_Q36_GDN_BA_OVERLAP",
    "q36 GDN layers: in_proj_ba runs on the aux stream beside in_proj_qkvz in every captured forward (FULL decode "
    "graphs, breakable graphs of mixed steps) at any row count (q36 Fwd::gdn: side stream for every non-fold step); "
    "stock overlaps only up to 256 rows. Eager forwards stay serial (host cost of the stream switch)",
)
GDN_MIXED_MXFP8_EPI = define(
    "VLLM_Q36_GDN_MIXED_MXFP8_EPI",
    "graph-mode GDN cores of mixed / prefill-only steps (VLLM_Q36_MIXED_GRAPH_GDN): the decode rows' q36 decode and "
    "the prefill rows' gated norm write out_proj's MXFP8 input (R128c4) instead of bf16 + out_proj's act_quant "
    "(q36 Fwd::gdn passes `quant` to prefill and decode); bitwise the same activation",
)
DRAFT_PREFILL_PRUNE_PW = define(
    "VLLM_Q36_DRAFT_PREFILL_PRUNE_PW",
    "with VLLM_Q36_DRAFT_PREFILL_PRUNE: PIECEWISE draft prefills (the first MTP pass of mixed steps) are pruned too: "
    "o_proj / MoE / final norm of the MTP layer on min(tokens, max_num_reqs) rows per token bucket (the request's "
    "sampled rows, padded with row 0; padded results land in a scratch row) instead of every row",
)
MTP_FIRST_COMPACT = define(
    "VLLM_Q36_MTP_FIRST_COMPACT",
    'Configure mtp first compact.',
)
