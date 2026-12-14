# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

R5_FC2_TILE_FIT = define(
    "VLLM_Q36_R5_FC2_TILE_FIT",
    "TP4 fc2_push (vllm/q36/tp4/fc1_only.py run_fc1_for_push): admit a decode MoE call into the 4-in-1 FC2 + combine + "
    "all-reduce + add-RMSNorm kernel whenever its tile list fits the kernel's shared memory (227 KiB, the same formula "
    "as fc2_push_ops.cu's fc2_push_smem / q36 fc2push::fits) instead of the port's fixed caps of 38 (MXFP8) / 49 "
    "(MXFP4) tiles. The cap kept the MTP layer's 6-row first draft pass (MXFP8 experts, 49 tiles) on the trtllm-gen "
    "FC2 + ar_moe_combine_norm path. Draft-side arithmetic only (FC2 accumulation order of the first draft pass)",
)
