# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip(), 0)

def _choice(*names: str):
    def parse(raw: str) -> str:
        v = raw.strip().lower()
        if v not in names:
            raise ValueError(f"one of {names}")
        return v

    return parse

SPLIT_PLANNER = define(
    "VLLM_Q36_ATTN_SPLIT_PLANNER",
    "trtllm-gen decode/verify KV split from q36's policy (latency/bandwidth/scratch, wave capped at "
    "VLLM_Q36_ATTN_SPLIT_CAP), passed to FlashInfer as its SM count",
)
SPLIT_CAP = define(
    "VLLM_Q36_ATTN_SPLIT_CAP",
    "cap on the one-wave split of the planner; 0 = q36's 40 (binds at 1-2 decoders), < 0 = no cap",
    default=0,
    parse=_int,
)
KV_LEN_ORDER = define(
    "VLLM_Q36_ATTN_KV_LEN_ORDER",
    "order the decode requests of each step longest KV first (q36: CTAs launch in batch order)",
)

PREP = define(
    "VLLM_Q36_ATTN_PREP",
    "q36 attn_prep kernel: QK RMSNorm + partial RoPE + FP8 Q + paged KV write in one launch (target and MTP layers)",
)
PREP_TPB4_MIN_TOKENS = define(
    "VLLM_Q36_ATTN_PREP_TPB4_MIN_TOKENS",
    "attn_prep packs 4 tokens per block from this many tokens; 0 = q36's 512, < 0 = never",
    default=0,
    parse=_int,
)

GATE_QUANT = define(
    "VLLM_Q36_ATTN_GATE_QUANT",
    "attention output gate (sigmoid(g) * o) fused with o_proj's MXFP8 input quant in one kernel (MXFP8 o_proj only)",
)

DIE_ATTN = define(
    "VLLM_Q36_ATTN_DIE",
    "die-aware decode/verify attention (attn::decode_dl) on die-local target KV from VLLM_Q36_ATTN_DIE_MIN_DECODERS "
    "decoders; smaller batches run trtllm-gen on the same pages",
)
DIE_MIN_DECODERS = define(
    "VLLM_Q36_ATTN_DIE_MIN_DECODERS",
    "fewest decode requests whose target attention runs attn::decode_dl; 0 = q36's 24",
    default=0,
    parse=_int,
)
DIE_LOCAL_KV = define(
    "VLLM_Q36_ATTN_DIE_LOCAL_KV",
    "die-localized KV memory (blocks on the dies in runs of whole 2 MiB granules: 16 blocks of 2176 tokens) and the block "
    "allocator's striping (block i of every request on die i % 2); needs two locality domains",
)

KV4_MTP = define(
    "VLLM_Q36_ATTN_KV4_MTP",
    "MTP-layer KV stored as NVFP4 (q36 KV4 layout inside the FP8 page slots), read by attn::decode_kv4; the first "
    "draft pass attends only each request's sampled row",
)

KV4_FIRST_PDL = define(
    "VLLM_Q36_ATTN_KV4_FIRST_PDL",
    "the first MTP pass's attn::decode_kv4 launched with PDL in its late-metadata form (kv_lens / rows read after "
    "griddepcontrol.wait: they come from the kernel right in front of it); q36 launches every attention kernel with "
    "PDL. Scheduling only: outputs bitwise the same",
)

K8V4 = define(
    "VLLM_Q36_ATTN_K8V4",
    'Configure attn k8v4.',
    default="",
    parse=_choice("", "dual", "single"),
)
K8V4_SCRATCH_PAGES = define(
    "VLLM_Q36_ATTN_K8V4_SCRATCH_PAGES",
    "single store: the scheduler's per-step budget of 128-token FP8 prefill image pages (q36 --k8v4-scratch-pages); "
    "the scratch holds this plus one max_model_len sequence; 0 = 8192",
    default=0,
    parse=_int,
)

KF_PREFILL = define(
    "VLLM_Q36_ATTN_KF_PREFILL",
    "Kernel Factory CuTe DSL prefill attention with q36's seeded lazy anchor and Rubin planner tie-break, for prefill "
    "launches whose every row has KV >= VLLM_Q36_ATTN_KF_MIN_KV",
)
KF_MIN_KV = define(
    "VLLM_Q36_ATTN_KF_MIN_KV",
    "smallest KV length of every prefill row for the KF prefill attention; 0 = q36's recipe gate 4096",
    default=0,
    parse=_int,
)

def split_cap() -> int:
    v = int(SPLIT_CAP.get())
    return 40 if v == 0 else max(v, 0)

def prep_tpb4_min_tokens() -> int:
    v = int(PREP_TPB4_MIN_TOKENS.get())
    return 512 if v == 0 else (0 if v < 0 else v)

def die_min_decoders() -> int:
    v = int(DIE_MIN_DECODERS.get())
    return 24 if v <= 0 else v

def kf_min_kv() -> int:
    v = int(KF_MIN_KV.get())
    return 4096 if v <= 0 else v
