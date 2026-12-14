# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

R6F_PREFILL2_PUBLISH_I64 = define(
    "VLLM_Q36_R6F_PREFILL2_PUBLISH_I64",
    'Configure r6f prefill2 publish i64.',
)

R6F_PREFILL2_MTPS_STAGED = define(
    "VLLM_Q36_R6F_PREFILL2_MTPS_STAGED",
    "Admission steps (vllm/q36/mtp_sampler/state.py Q36SamplerState.apply_staged_writes, in sample_tokens before the "
    "lm_head / sampler): the added rows' slot ids, eligibility and draft top-k, and the penalized rows to rebuild, go "
    "to the device in ONE H2D copy from a persistent pinned ring slot (reused after its copy event) into a persistent "
    "device staging buffer, instead of four torch.from_numpy(...).pin_memory().to(device) / torch.tensor(...) uploads "
    "from the caching host allocator; np.unique is skipped for one added row; the two Triton launches "
    "(_sync_rows_kernel, _pack_bits_kernel) go through vllm/q36/mixed_step/r6_triton.py FastLaunch. Same "
    "index_copy_ kernels, Triton "
    "kernels, arguments, values and stream order",
)

R6F_PREFILL2_GDN_CONV_LAZY = define(
    "VLLM_Q36_R6F_PREFILL2_GDN_CONV_LAZY",
    "GDN metadata build of prefill / mixed steps (vllm/v1/attention/backends/gdn_attn.py build): the stock "
    "causal-conv1d metadata (compute_causal_conv1d_metadata: a Python loop over the rows' 8-token blocks, two pinned "
    "host tensors, two device fills and two H2D copies) is built only when the stock causal_conv1d_fn reads it "
    "(GDNAttentionMetadata.r6f_fill_conv; once per build, shared by every replace() copy as build()'s tensors are), "
    "not for steps the lean GDN prefill serves (it never reads it). Same host input, same tensors where read",
)

R6F_PREFILL2_ALIGNED_FAST = define(
    "VLLM_Q36_R6F_PREFILL2_ALIGNED_FAST",
    "Python-driven steps' Mamba aligned state indices (vllm/v1/worker/gpu/model_states/mamba_hybrid.py prepare_attn -> "
    "MambaSpecDecodeGPUContext.compute_aligned_state_indices): the get_aligned_state_indices_multi_group_kernel "
    "launch through vllm/q36/mixed_step/r6_triton.py FastLaunch (Triton's own compiled kernel for the argument "
    "specialization, called through its launcher) instead of JITFunction.run per step. Same checks, kernel, "
    "arguments, grid, num_warps and stream",
)

R6F_PREFILL2_PEN_STAGED = define(
    "VLLM_Q36_R6F_PREFILL2_PEN_STAGED",
    "Admission steps' penalties bincount (vllm/v1/worker/gpu/sample/penalties.py PenaltiesState._q36_lean_bincount, "
    "VLLM_Q36_MIXED_HOST_PENALTY): its up to four async_tensor_h2d uploads (new rows, repetition rows, selected rows, "
    "prompt switches) in one H2D from a persistent pinned ring slot (vllm/q36/mixed_step/r6f_stage.py) and the "
    "_q36_bincount_lean_kernel launch through vllm/q36/mixed_step/r6_triton.py FastLaunch. Same index_fill_ kernels, "
    "bincount kernel, arguments, grid, values and stream order",
)
