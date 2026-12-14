# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _spacing(raw: str) -> int:
    v = raw.strip().lower()
    if v in ("", "0", "off", "no", "false"):
        return 0
    n = int(v)
    if n < 0:
        raise ValueError("must be >= 0 (tokens; 0 = off)")
    return n

GDN_CKPT_LADDER = define(
    "VLLM_Q36_GDN_CKPT_LADDER",
    "GDN state ladder (tokens, q36's prefill_ckpt_min_spacing 4096; 0 = off, nightly): a prompt-tail / prefill GDN "
    "state of a conversation that falls out of its newest two (tip + fallback) stays in normal LRU (so the host tier "
    "may store it) when it lies at least this many tokens above the conversation's last kept state below it; "
    "otherwise it is deprioritized as nightly does. Decode-produced states keep nightly's rule. A turn whose newest "
    "two states were lost then recomputes from the nearest rung, not the whole path",
    default=0,
    parse=_spacing,
)

def _fraction(raw: str) -> float:
    v = raw.strip().lower()
    if v in ("", "0", "0.0", "off", "no", "false"):
        return 0.0
    f = float(v)
    if not 0.0 <= f < 1.0:
        raise ValueError("a fraction of the device blocks in [0, 1)")
    return f

GDN_CKPT_RESERVE = define(
    "VLLM_Q36_GDN_CKPT_RESERVE",
    "device reserve for GDN states (fraction of the KV blocks; q36's ckpt_fraction 0.2; 0 = off, nightly): free "
    "cached GDN-state blocks are held off the free queue, up to this share of the pool, and evicted only after every "
    "block of the queue (KV blocks never push them out); when the reserve is full the oldest leaves for the queue's "
    "tail (a normal LRU life from there): it protects the newest states and caps nothing",
    default=0.0,
    parse=_fraction,
)

GDN_CKPT_HOST_RESERVE = define(
    "VLLM_Q36_GDN_CKPT_HOST_RESERVE",
    "diagnostic for H2 (host checkpoint share, q36's host_ckpt_fraction 0.1; side:host-tier-2's item): the same "
    "reserve as VLLM_Q36_GDN_CKPT_RESERVE on the host tier's CPU block pool (fraction of its blocks; 0 = off): "
    "host-tier GDN states are evicted after every host full-attention block, up to this share",
    default=0.0,
    parse=_fraction,
)
GDN_NO_FALLBACK_TIP = define(
    "VLLM_Q36_GDN_NO_FALLBACK_TIP",
    'Configure gdn no fallback tip.',
)

CKPT_STORE = define(
    "VLLM_Q36_CKPT_STORE",
    'Configure ckpt store.',
)

def _store_fraction(raw: str) -> float:
    f = float(raw.strip())
    if not 0.0 < f < 0.9:
        raise ValueError("a fraction in (0, 0.9)")
    return f

CKPT_STORE_FRACTION = define(
    "VLLM_Q36_CKPT_STORE_FRACTION",
    "VLLM_Q36_CKPT_STORE: fraction of the device KV memory given to GDN checkpoint records (q36-server "
    "--ckpt-fraction, default 0.2); the KV pool keeps the rest",
    default=0.2,
    parse=_store_fraction,
)

CKPT_STORE_HOST_FRACTION = define(
    "VLLM_Q36_CKPT_STORE_HOST_FRACTION",
    "VLLM_Q36_CKPT_STORE: fraction of the host tier (VLLM_Q36_HOST_KV_GIB) given to GDN checkpoint records "
    "(q36-server --host-ckpt-fraction, default 0.1); the host KV blocks keep the rest",
    default=0.1,
    parse=_store_fraction,
)

CKPT_STORE_BACKUP_WINDOW = define(
    "VLLM_Q36_CKPT_STORE_BACKUP_WINDOW",
    "VLLM_Q36_CKPT_STORE: device records without a host copy that a step's background backup looks at, lowest rank "
    "first (q36 SchedPolicy::backup_window_ckpts, 64; 0 = no backups, evict-to-host copies only)",
    default=64,
    parse=int,
)

CKPT_STORE_BACKUP_MIB = define(
    "VLLM_Q36_CKPT_STORE_BACKUP_MIB",
    "VLLM_Q36_CKPT_STORE: least backup bytes per step, MiB (q36 max_backup_bytes_per_step 256 MiB, raised to twice "
    "the moving average of checkpoint evictions)",
    default=256,
    parse=int,
)
