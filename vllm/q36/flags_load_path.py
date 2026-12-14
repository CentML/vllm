# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

_NOW_MODES = ("q36", "always", "never")

def _now(raw: str) -> str:
    v = raw.strip().lower() or "q36"
    if v not in _NOW_MODES:
        raise ValueError(f"one of {', '.join(_NOW_MODES)}")
    return v

def _int(raw: str) -> int:
    v = int(raw.strip() or 0)
    if v < 0:
        raise ValueError("must be >= 0")
    return v

_NUMA_MODES = ("off", "preferred", "bind", "auto")

def _numa(raw: str) -> str:
    v = raw.strip().lower() or "off"
    if v in ("0", "false", "no"):
        return "off"
    if v not in _NUMA_MODES:
        raise ValueError(f"one of {', '.join(_NUMA_MODES)}")
    return v

LOAD_PATH = define(
    "VLLM_Q36_LOAD_PATH",
    'Configure load path.',
)
LOAD_PATH_NOW = define(
    "VLLM_Q36_LOAD_PATH_NOW",
    "VLLM_Q36_LOAD_PATH: when an admission's loads run in the step's pre-ops and the request is computed in the "
    "admitting step: 'q36' (default: only when the step has no other work, q36 sched.rs add_prefills / admit), "
    "'always' (every admission: the copy then waits for the previous step and the step waits for the copy), 'never' "
    "(always overlap the step and compute the request in the next one)",
    default="q36",
    parse=_now,
)
LOAD_PATH_WATERMARK_TOKENS = define(
    "VLLM_Q36_LOAD_PATH_WATERMARK_TOKENS",
    "VLLM_Q36_LOAD_PATH: admission watermark in tokens of full-attention KV, per full-attention cache group (q36 "
    "SchedPolicy::admission_watermark_pages 16 x 128-token pages = 2048); converted to blocks of the group's block "
    "size, so the rule is page-size agnostic",
    default=2048,
    parse=_int,
)
LOAD_PATH_ACCOUNTING = define(
    "VLLM_Q36_LOAD_PATH_ACCOUNTING",
    "VLLM_Q36_LOAD_PATH: q36's admission check for every fresh admission (free + evictable - resident prefills' "
    "remaining blocks >= loads + prompt blocks + watermark; otherwise the head of the queue waits, FCFS). Off: only "
    "admissions with loads are checked",
    default=True,
)
HOST_KV_NUMA = define(
    "VLLM_Q36_HOST_KV_NUMA",
    "'simple-lazy' host KV tier: place its pinned pages on the GPU's NUMA node before they are populated (mbind): "
    "'preferred' (fall back to other nodes when the node is short), 'bind' (strict), 'auto' (bind when the node's "
    "free + inactive file memory holds the tier with 10% to spare, else preferred), 'off' (first touch, stock). The "
    "placement of a sample of pages is logged either way",
    default="off",
    parse=_numa,
)
