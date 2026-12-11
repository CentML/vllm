# SPDX-License-Identifier: Apache-2.0

import functools

from vllm.q36.flags import define

GRAPH_EARLY_COPIES = define(
    "VLLM_Q36_GRAPH_EARLY_COPIES",
    'Configure graph early copies.',
)
DRAFT_SLOT_NOPAD = define(
    "VLLM_Q36_DRAFT_SLOT_NOPAD",
    'Configure draft slot nopad.',
)

MTP_PREP_FUSED = define(
    "VLLM_Q36_MTP_PREP_FUSED",
    "each MTP pass reads its input ids, embedding rows and both pre-fc norms in one Triton launch (q36 mtp_prep) "
    "instead of an int64 cast, an embedding gather and fused_pre_fc_norms (bitwise the same; unquantized TP1 "
    "embedding only)",
)
MTP_PREP_CUDA = define(
    "VLLM_Q36_MTP_PREP_CUDA",
    "use CUDA PDL mtp_prep_kernel (q36_ops::gemm_mtp_prep) instead of Triton _embed_pre_fc_norms_kernel for "
    "VLLM_Q36_MTP_PREP_FUSED (enables PDL overlap with skinny_bf16 mtp.fc)",
)
MTP_FC_SKINNY = define(
    "VLLM_Q36_MTP_FC_SKINNY",
    "mtp.fc (BF16 2048 x 4096) runs q36's skinny BF16 GEMM at <= 24 rows (q36 MTP_FC_SKINNY_MAX_T, PDL with "
    "VLLM_Q36_MOE_GEMM_PDL): moe-gemm's VLLM_Q36_BF16_SKINNY installs per decoder layer and never reached mtp.fc, "
    "which is outside the MTP decoder layer",
)

POST_UPDATE_VEC = define(
    "VLLM_Q36_POST_UPDATE_VEC",
    'Configure post update vec.',
)

MTP_TAIL_ADVANCE = define(
    "VLLM_Q36_MTP_TAIL_ADVANCE",
    'Configure mtp tail advance.',
)
MTP_TAIL_FIRST = define(
    "VLLM_Q36_MTP_TAIL_FIRST",
    "first MTP pass glue in fewer launches: the drafter idx_mapping copy + -1 padding inside the prepare-prefill "
    "kernel, the sampling keys (gathered position + 1) written straight into sample_src_positions, and draft token 0, "
    "the hidden row and the position written back by one epilogue kernel (stock: index + add before the pass, four "
    "copies after the draft sampler, copy_ + fill_ for idx_mapping). Same values",
)
MTP_TAIL_STATS = define(
    "VLLM_Q36_MTP_TAIL_STATS",
    "the model runner's per-request drafted / verified draft counts (spec-decode metrics, read right after verify) "
    "in one kernel instead of seven torch ops (index, compare, cast, sum, diff, sub, minimum); same int64 values",
)
MTP_TAIL_KBT_ROWS = define(
    "VLLM_Q36_MTP_TAIL_KBT_ROWS",
    "FULL draft decode graphs: map only the rows of the drafter's kernel block tables that the graph reads (its "
    "padded request count) instead of every max_num_seqs row each step (one elementwise add over the whole table)",
)

@functools.cache
def mtp_tail_flags() -> tuple[bool, bool, bool, bool]:

    return bool(MTP_TAIL_ADVANCE), bool(MTP_TAIL_FIRST), bool(MTP_TAIL_STATS), bool(MTP_TAIL_KBT_ROWS)
