# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

R6_PREFILL_ZERO_RING = define(
    "VLLM_Q36_R6_PREFILL_ZERO_RING",
    "Admission steps (model_runner.update_requests): the block ids of the KV blocks to zero go to the device from a "
    "persistent pinned ring (4 slots, one H2D on the compute stream) instead of a fresh pinned tensor from the caching "
    "host allocator per step (torch.tensor(pin_memory=True): allocator lock, cudaEventRecord / cudaEventQuery calls). "
    "The same _zero_kv_blocks_kernel launch, grid and block ids (vllm/q36/mixed_step/r6_prefill.py ZeroRing)",
)

R6_PREFILL_PREP_LEAN = define(
    "VLLM_Q36_R6_PREFILL_PREP_LEAN",
    "Fused mixed prep (VLLM_Q36_MIXED_PREP, vllm/q36/mixed_step/prep.py FusedMixedPrep.prepare): the per-step host "
    "work without the per-call lookups (vllm.envs attribute, function-level imports, torch.cuda.current_stream / "
    "torch.cuda.stream context objects): the same pinned ring, H2D on the copy stream, events and host_mixed_prep "
    "launch in the same order",
)

R6_PREFILL_OUT_RING = define(
    "VLLM_Q36_R6_PREFILL_OUT_RING",
    "Steps whose sampled tokens leave through vLLM's AsyncOutput (prefill / mixed / stock steps; not the whole-step "
    "graphs, whose entries keep their own outputs): the D2H copies of sampled_token_ids, num_sampled_tokens and the "
    "drafted / verified counts go into a ring slot's persistent pinned buffers, with the slot's reused copy event, "
    "instead of a fresh pinned tensor per copy from the caching host allocator and a new CUDA event per step "
    "(cudaEventCreate / cudaEventRecord / cudaEventQuery between the sampler and the drafts). A slot is reused only "
    "after its output was consumed (get_output); never inside a CUDA graph capture; all slots busy: the stock copies "
    "(vllm/v1/worker/gpu/async_utils.py). Same values, same copy stream and order",
)

R6_PREFILL_LAYER_LEAN = define(
    "VLLM_Q36_R6_PREFILL_LAYER_LEAN",
    'Configure r6 prefill layer lean.',
)

R6_PREFILL_NORM_FAST = define(
    "VLLM_Q36_R6_PREFILL_NORM_FAST",
    'Configure r6 prefill norm fast.',
)

R6_PREFILL_PREP_FAST = define(
    "VLLM_Q36_R6_PREFILL_PREP_FAST",
    "The prefill / mixed step's input-prep Triton launches through vllm/q36/mixed_step/r6_triton.py FastLaunch "
    "(Triton's own compiled kernel for the argument specialization, called through its launcher): the KV-block "
    "zeroing of ZeroRing (with VLLM_Q36_R6_PREFILL_ZERO_RING), the fused staged writes "
    "(vllm/v1/worker/gpu/buffer_utils.py FusedStagedWriter.apply: W3 admission writes) and the Mamba align "
    "preprocess (vllm/v1/worker/gpu/model_states/mamba_hybrid.py preprocess_state). Same kernels, arguments, grids "
    "and stream",
)

R6_PREFILL_KF_EARLY = define(
    "VLLM_Q36_R6_PREFILL_KF_EARLY",
    'Configure r6 prefill kf early.',
)
