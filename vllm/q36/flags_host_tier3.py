# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

def _int(raw: str) -> int:
    return int(raw.strip() or 0)

def _float(raw: str) -> float:
    return float(raw.strip() or 0)

HOST_EVICT_RANK = define(
    "VLLM_Q36_HOST_EVICT_RANK",
    'Configure host evict rank.',
)
DIE_EVICT = define(
    "VLLM_Q36_DIE_EVICT",
    "with VLLM_Q36_HOST_EVICT_RANK and VLLM_Q36_ATTN_DIE_LOCAL_KV: q36's per-die eviction (cache.rs alloc_page / "
    "remove_subtree): a block for die d is die d's lowest-ranked free or evictable block however deep in the free "
    "queue (spill to the other die only when d has none), and a full-attention block that leaves the device without "
    "a host copy takes the part of the tree below it with it, on both tiers (no holes: nothing stays cached behind it)",
)
DIE_EVICT_SCAN = define(
    "VLLM_Q36_DIE_EVICT_SCAN",
    "VLLM_Q36_DIE_EVICT: most free-queue entries the striped allocator looks at for a block of the wanted die before "
    "it spills (attention-kv's own window is 64)",
    default=4096,
    parse=_int,
)
HOST_KV_BACKUP = define(
    "VLLM_Q36_HOST_KV_BACKUP",
    "with VLLM_Q36_HOST_EVICT_RANK: q36's host write policy (cache.rs backup / backup_budget / alloc_host_page) instead "
    "of the lazy store window: each step, background device-to-host backups of the lowest-ranked evictable blocks that "
    "can produce a hit (covered full-attention blocks, complete GDN states) and have no host copy, among the first "
    "2048 of the eviction order, at least VLLM_Q36_HOST_KV_BACKUP_MIN_MIB per step, raised to "
    "VLLM_Q36_HOST_KV_BACKUP_RATE x the recent eviction rate; a host entry is replaced only by higher-ranked data "
    "(vllm/q36/kv_capacity/backup.py)",
)
HOST_KV_BACKUP_WINDOW = define(
    "VLLM_Q36_HOST_KV_BACKUP_WINDOW",
    "VLLM_Q36_HOST_KV_BACKUP: backup candidates per step, the first N 128-token pages' worth of evictable blocks of "
    "the eviction order (q36 backup_window_pages 2048 = 171 blocks of 1536 tokens)",
    default=2048,
    parse=_int,
)
HOST_KV_BACKUP_MIN_MIB = define(
    "VLLM_Q36_HOST_KV_BACKUP_MIN_MIB",
    "VLLM_Q36_HOST_KV_BACKUP: least backup bytes per step, MiB (q36 max_backup_bytes_per_step 256 MiB)",
    default=256,
    parse=_int,
)
HOST_KV_BACKUP_RATE = define(
    "VLLM_Q36_HOST_KV_BACKUP_RATE",
    "VLLM_Q36_HOST_KV_BACKUP: backups per step at least this many times the moving average of evictions of blocks that "
    "could produce a hit (q36: 2)",
    default=2.0,
    parse=_float,
)
HOST_KV_BACKUP_SYNC_EVICT = define(
    "VLLM_Q36_HOST_KV_BACKUP_SYNC_EVICT",
    "VLLM_Q36_HOST_KV_BACKUP: an evicted block that could produce a hit and has no host copy yet is copied to the host "
    "before the step's forward overwrites it (q36 evict_kv / evict_ck KvToHost pre-op, on the compute stream), when "
    "the host has room or lower-ranked data; otherwise it is dropped",
    default=True,
)
HOST_KV_BACKUP_NO_DEMOTE = define(
    "VLLM_Q36_HOST_KV_BACKUP_NO_DEMOTE",
    "VLLM_Q36_HOST_KV_BACKUP: a background backup never replaces the host copy of a block whose device copy is itself "
    "evictable (it leaves the device first and then needs that copy; q36 alloc_host_page(.., backup = true))",
    default=True,
)
HOST_CKPT_FRACTION = define(
    "VLLM_Q36_HOST_CKPT_FRACTION",
    "with VLLM_Q36_HOST_KV_BACKUP: share of the host tier's blocks held for GDN states, apart from the full-attention "
    "blocks (q36 --host-ckpt-fraction 0.1: its checkpoints have their own host pool, KS-11): a state replaces only "
    "lower-ranked states, a full-attention block only lower-ranked full-attention blocks; 0 = one shared pool",
    default=0.0,
    parse=_float,
)
HOST_EVICT_UNCOVERED = define(
    "VLLM_Q36_HOST_EVICT_UNCOVERED",
    "with VLLM_Q36_HOST_KV_BACKUP: host blocks that can produce no hit (full-attention blocks no counting GDN state "
    "needs, blocks cut off from the root, blocks of incomplete states) are replaced before any ranked host data, as "
    "KS-04's class 0 on the device (q36's host evicts by rank alone, but keeps its checkpoints apart, so it holds few "
    "such blocks)",
)
CKPT_PREFER = define(
    "VLLM_Q36_CKPT_PREFER",
    "with VLLM_Q36_HOST_EVICT_RANK: q36's checkpoint eviction preferences (cache.rs keys_of ck class, supersede; "
    "sched.rs supersede_resumed_ckpts) instead of nightly's tip / fallback deprioritization: preferred victims are "
    "GDN states superseded (a request resumed from them and saved its own prompt tail, or resumed from another state "
    "of the request that saved them) or shadowed by a deeper state without reuse credit; restores and prompt-side "
    "saves (tails, branch points) give credit; preferred victims are evicted first and never copied to the host",
)
