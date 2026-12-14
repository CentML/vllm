# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

COPY_BATCH = define(
    "VLLM_Q36_COPY_BATCH",
    "one q36_ops.copy_batch launch per step (q36 copy_batch_kernel: regions by value, 64 KiB per CTA) for the step's "
    "admission work: the GDN state restores of admitted requests (hit block -> the step's block, every conv / SSM "
    "state; taken out of vLLM's align precopy for those rows), the KV copy-on-write of partial prefix hits (FP8 pages "
    "and K8V4 side pools, instead of the Triton run copy + H2D and the per-layer index_copy_) and the admitted slots' "
    "int32 resets (accepted count, state column, q36 GDN counters; stock: one fill launch per value). Same bytes",
)
