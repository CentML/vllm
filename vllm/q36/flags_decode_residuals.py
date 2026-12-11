# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

SPLIT_ONE_WAVE = define(
    "VLLM_Q36_SPLIT_ONE_WAVE",
    "q36 split planner without its latency term ceil(max_kv / 16384): decode / verify splits fill one wave of the SMs "
    "(cap 40 at 1-2 decoders), as FlashInfer's own rule. Decode graphs are captured with max_kv = max_model_len, so "
    "the term gives 16 splits (2-4 waves) from 7 decoders on. Faster for batches of similar KV lengths, slower for "
    "skewed ones (one long context among short ones: MLPerf traffic), so off in the recipe "
    "(needs VLLM_Q36_ATTN_SPLIT_PLANNER)",
)

SERVING_WARMUP = define(
    "VLLM_Q36_SERVING_WARMUP",
    "before the engine core reports ready, run synthetic requests through the real scheduler and worker for the "
    "step shapes serving reaches that warm-up and pre-capture do not: a prefill-length sweep, mixed prefill + decode "
    "steps at 1..max_num_seqs decoders and short / long contexts (trtllm-gen variants the split planner picks), GDN "
    "prefix-cache checkpoint stores and hits, KF prefill, single seeded / greedy requests (stock sampler, their "
    "whole-step keys); then reset the prefix cache",
)

KV4_FIRST_FUSED = define(
    "VLLM_Q36_KV4_FIRST_FUSED",
    "NVFP4 MTP first draft pass: the sampled rows and their KV lengths in one Triton launch instead of seven torch "
    "ops (same values; VLLM_Q36_ATTN_KV4_MTP)",
)

KF_FORM_CACHE = define(
    "VLLM_Q36_KF_FORM_CACHE",
    "keep the Kernel Factory prefill attention's compiled kernel forms as AOT objects under "
    "$VLLM_CACHE_ROOT/q36_kf_forms and load them at later starts instead of compiling all 72 again (~72 s)",
)
