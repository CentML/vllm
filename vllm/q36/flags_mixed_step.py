# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _search(raw: str) -> str:
    v = raw.strip().lower()
    if v not in ("", "full", "r2", "r3"):
        raise ValueError("use full, r2 or r3")
    return v

KF_SEARCH = define(
    "VLLM_Q36_KF_SEARCH",
    "KF prefill planner search space: r3 = q36 4e88500's default (base waves 1/4..4, no chunk / dense grid, no "
    "filler); full = the KF solution's search (attention-kv's choice, ~10x the host time); empty = full",
    default="",
    parse=_search,
)

GDN_MIXED_LEAN = define(
    "VLLM_Q36_GDN_MIXED_LEAN",
    "GDN prefill rows of mixed / prefill-only steps (VLLM_Q36_GDN_DECODE on): the stock kernels with the per-step "
    "work done once per step and KV-cache group and no per-layer dispatch (bitwise equal to the stock path)",
)
GDN_MIXED_SLOT = define(
    "VLLM_Q36_GDN_MIXED_SLOT",
    "with VLLM_Q36_GDN_MIXED_LEAN: FlashInfer slot addressing (the chunk kernel reads / writes the bf16 state pool "
    "and stores checkpoints into their blocks: no gather, fp32 copy, scatter or recurrent export; q36's data flow)",
)
GDN_MIXED_Q36NORM = define(
    "VLLM_Q36_GDN_MIXED_Q36NORM",
    "with VLLM_Q36_GDN_MIXED_LEAN: q36's gated RMS norm kernel (gdn_gated_norm) for the prefill rows instead of the "
    "Triton layer_norm_fwd (q36 numerics, as the decode rows)",
)

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

PREFIX_MATCH_UNIT = define(
    "VLLM_Q36_PREFIX_MATCH_UNIT",
    "--prefix-match-unit where the command line sets none (0 = stock: hits land on the 1152-token hybrid block). "
    "128 = q36's page: prompt-tail GDN checkpoints and hits at 128-token boundaries inside a block",
    default=0,
    parse=_int,
)
MAMBA_BRANCH_CKPT = define(
    "VLLM_Q36_MAMBA_BRANCH_CKPT",
    "--enable-mamba-shared-prefix-checkpoint: also checkpoint the GDN state where a request branches off a cached "
    "prefix (q36-sched branch_ckpts, on by default in q36)",
)
GDN_META_REGROUP = define(
    "VLLM_Q36_GDN_META_REGROUP",
    "steps with prefill rows: the other GDN KV-cache groups' metadata copied from the first group's with their own "
    "state / checkpoint blocks (vLLM rebuilds every group when the step has prefill checkpoints)",
)
