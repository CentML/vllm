# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

KF4_PREFILL = define(
    "VLLM_Q36_KF4_PREFILL",
    "Kernel Factory paged-FP8 prefill attention (q36's seeded-anchor KF kernel with HQ / HKV / GROUP = 4 / 1 / 4: "
    "a 128-row MMA tile = 4 heads x 32 tokens; head-aware C++ planner) for the prefill rows of a TP4 rank (4 q / 1 kv "
    "heads, FP8 Q, paged FP8 KV, page 128), for launches whose every row has KV >= VLLM_Q36_ATTN_KF_MIN_KV (default "
    "4096) and an exact KV length; other launches stay on trtllm-gen. Every reachable kernel form is compiled at the "
    "FlashInfer metadata builder's creation (startup). FP8 P x V: not bitwise vs trtllm-gen",
)
