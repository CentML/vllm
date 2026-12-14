# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

MIXED_GRAPH_GDN = define(
    "VLLM_Q36_MIXED_GRAPH_GDN",
    "mixed / prefill-only steps: the 30 GDN layer cores are captured inside the breakable CUDA graph of the step's "
    "token bucket (no eager break per GDN layer) and read the step's decode count, prefill rows, state blocks and "
    "checkpoints from persistent buffers staged once per step; needs VLLM_Q36_GDN_DECODE, _GDN_MIXED_LEAN, _SLOT, "
    "_Q36NORM. Steps outside its envelope: see VLLM_Q36_MIXED_GRAPH_FALLBACK",
)
MIXED_GRAPH_FALLBACK = define(
    "VLLM_Q36_MIXED_GRAPH_FALLBACK",
    "with VLLM_Q36_MIXED_GRAPH_GDN, steps outside the graph-mode envelope run: graph = a second breakable graph per "
    "token bucket with the GDN cores as eager breaks (the pre-fix path; captured at start, ~2x the breakable "
    "graphs), eager = the whole forward eager",
    default="graph",
    parse=lambda raw: raw.strip().lower() or "graph",
)
MIXED_GRAPH_LEAN_META = define(
    "VLLM_Q36_MIXED_GRAPH_LEAN_META",
    "with VLLM_Q36_MIXED_GRAPH_GDN: steps the graph-mode GDN cores take skip vLLM's GDN metadata build (and the other "
    "groups' regroup); the step's rows, checkpoints and state blocks are staged from the input batch and the aligned "
    "state indices",
)
MIXED_GRAPH_VERIFY = define(
    "VLLM_Q36_MIXED_GRAPH_VERIFY",
    "debug (with _LEAN_META): also build the stock GDN metadata of lean steps, stage the step from it and compare "
    "the staged buffers (synchronizes every step; mismatches counted and logged)",
)
MIXED_ATTN_LEAN = define(
    "VLLM_Q36_MIXED_ATTN_LEAN",
    "mixed / prefill-only steps whose prefill rows run KF attention: each attention layer's eager core launches the "
    "stock path's kernels (KF prefill, trtllm-gen or decode_dl decode) with the per-step checks done once per step "
    "(bitwise = the stock path)",
)
MIXED_DEFER_SAMPLER = define(
    "VLLM_Q36_MIXED_DEFER_SAMPLER",
    "steps that add requests: apply the sampler's staged writes (sampling states, the penalties' prompt bincount, the "
    "q36 sampler mirrors) at the start of sample_tokens, after the forward is launched, instead of before the step's "
    "inputs and metadata (they only feed sampling)",
)
MIXED_KF_LAZY = define(
    "VLLM_Q36_MIXED_KF_LAZY",
    "plan the step's KF prefill attention at its first attention layer (inside the forward, while the GPU runs the "
    "first graph segment) instead of in the metadata build before the forward (the same plan)",
)
MIXED_COW_CACHE = define(
    "VLLM_Q36_MIXED_COW_CACHE",
    "copy-on-write block copies of partial prefix-cache hits (update_requests) with the per-view block layout cached "
    "after the first call: the stock copy kernel and runs without walking every KV-cache view per step",
)
MIXED_TEXT_ROPE = define(
    "VLLM_Q36_MIXED_TEXT_ROPE",
    "M-RoPE models (Qwen-VL family): text-only requests stage no per-token position table at admission (their prefill "
    "positions are the token indices, delta 0; the positions kernel computes them as for decode tokens): no "
    "get_mrope_input_positions over the prompt and no 3 x prompt-length table write per new request",
)
MIXED_GRAPH_MAX_PREFILLS = define(
    "VLLM_Q36_MIXED_GRAPH_MAX_PREFILLS",
    "prefill rows a graph-mode mixed step takes (more: eager step); 0 = 64",
    default=0,
    parse=_int,
)
MIXED_GRAPH_STATS_S = define(
    "VLLM_Q36_MIXED_GRAPH_STATS_S",
    "log the mixed-graph counters (staged steps, eager fallbacks by reason) every this many seconds (0 = 60)",
    default=0,
    parse=_int,
)

MIXED_HOST_TOKENS = define(
    "VLLM_Q36_MIXED_HOST_TOKENS",
    "new requests stage only their prefill tokens from the prefix hit on (min(num_computed, prompt_len), 64-aligned) "
    "into the device-visible token history instead of the whole prompt (an agentic turn: ~0.4K of ~50K tokens): "
    "positions below it are read only by the repetition-penalty prompt mask, prompt logprobs, the thinking budget, "
    "multimodal pruning and history-scanning drafters, which keep the full write (per request or per runner); a "
    "request whose computed count later falls below the written start gets the missing range staged. Needs "
    "VLLM_Q36_MIXED_HOST_PENALTY",
)
MIXED_HOST_TOKENS_MIN = define(
    "VLLM_Q36_MIXED_HOST_TOKENS_MIN",
    "with VLLM_Q36_MIXED_HOST_TOKENS: skip the prefix only when it is at least this many tokens (0 = 1024)",
    default=0,
    parse=_int,
)
MIXED_HOST_PENALTY = define(
    "VLLM_Q36_MIXED_HOST_PENALTY",
    "new penalized requests: build the prompt-token bitmask only for requests with a repetition penalty (its only "
    "reader) and count output tokens only for resumed requests (prefill longer than the prompt); the output counts "
    "are zeroed as stock, no bincount launch when neither applies (MLPerf sampling: presence penalty only)",
)
MIXED_HOST_DRAFT_STATS = define(
    "VLLM_Q36_MIXED_HOST_DRAFT_STATS",
    "drafted / verified draft-token counts per request (sample_tokens outside the whole-step graph) in one kernel "
    "instead of six torch ops (gather, compare, sum, diff, sub, minimum); same int64 values",
)

MIXED_GRAPH_MAX_TOKENS = define(
    "VLLM_Q36_MIXED_GRAPH_MAX_TOKENS",
    'Configure mixed graph max tokens.',
    default=0,
    parse=_int,
)
MIXED_GRAPH_STRIDE = define(
    "VLLM_Q36_MIXED_GRAPH_STRIDE",
    "with VLLM_Q36_MIXED_GRAPH_MAX_TOKENS: token stride of the added sizes (0 = the platform grid: 512, then 1,024 and "
    "2,048 tokens). A step pads to the next size; q36's graphs are exact (no padding), so a finer grid trades capture "
    "time for less padded MoE / GEMM work (12,900 tokens: 13,312 on the platform grid, 13,056 at 256)",
    default=0,
    parse=_int,
)
MIXED_PREP = define(
    "VLLM_Q36_MIXED_PREP",
    'Configure mixed prep.',
)
MIXED_UPLOAD = define(
    "VLLM_Q36_MIXED_UPLOAD",
    "mixed steps: the KF prefill plan (4 arrays) and the graph-mode GDN staging block (2 arrays) each in one H2D on a "
    "copy stream (the KF plan into its device ring slot, released by an event; the GDN block issued at plan() time), "
    "the compute stream waiting on an event instead of queueing the copies in front of their consumers",
)
MIXED_CPP_DISPATCH = define(
    "VLLM_Q36_MIXED_CPP_DISPATCH",
    "q36:port-kern -- dispatch the breakable CUDA graph's mixed step (all graph segments + target attention breaks "
    "running KF prefill + attn_decode_dl [+ attn_image_k8v4]) in one GIL-free C++ call (q36_ops::attn_mixed_replay), "
    "skipping per-layer Python callbacks and view allocations; falls back to stock segment replay outside its envelope",
)
