# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

_OFF = {"", "0", "0.0", "off", "no", "false"}

def _host_gib(raw: str) -> float | str:
    v = raw.strip().lower()
    if v in _OFF:
        return 0.0
    if v == "auto":
        return "auto"
    gib = float(v)
    if gib < 0:
        raise ValueError("must be >= 0, 'auto' or empty")
    return gib

HOST_KV_GIB = define(
    "VLLM_Q36_HOST_KV_GIB",
    "host (pinned CPU) KV tier per engine, GiB, through one of nightly's native KV offload connectors "
    "(VLLM_Q36_HOST_KV_CONNECTOR): full-attention KV blocks and GDN state checkpoints of prefix-cache hits; 'auto' = q36's default (half of MemAvailable over the "
    "node's GPUs, at most 192); 0 = off. Ignored when the command line sets --kv-transfer-config or "
    "--kv-offloading-size",
    default=0.0,
    parse=_host_gib,
)
_CONNECTORS = ("simple-lazy", "simple", "offloading")

def _connector(raw: str) -> str:
    v = raw.strip().lower() or "simple-lazy"
    if v not in _CONNECTORS:
        raise ValueError(f"one of {', '.join(_CONNECTORS)}")
    return v

HOST_KV_CONNECTOR = define(
    "VLLM_Q36_HOST_KV_CONNECTOR",
    "which native connector holds the host KV tier: 'simple-lazy' (SimpleCPUOffloadConnector storing blocks as "
    "they near device eviction, anonymous pinned memory: the host tier adds to the device cache instead of mirroring "
    "it, as q36's backup window + evict-to-host does), 'simple' (the same, storing every block as it is cached) or "
    "'offloading' (OffloadingConnector, what --kv-offloading-size picks: stores every block as it is cached, into "
    "a /dev/shm region, which must hold the whole tier: 128 GiB on our pods)",
    default="simple-lazy",
    parse=_connector,
)
def _int(raw: str) -> int:
    return int(raw.strip() or 0)

HOST_KV_WINDOW_MAX = define(
    "VLLM_Q36_HOST_KV_WINDOW_MAX",
    "'simple-lazy': largest lazy store window in blocks (the window follows 2x the largest per-step block allocation "
    "of the last 64 steps, from nightly's own size up to this; vllm/q36/kv_capacity/connector.py)",
    default=2048,
    parse=_int,
)
HOST_KV_SYNC_INIT = define(
    "VLLM_Q36_HOST_KV_SYNC_INIT",
    "'offloading' connector only: pin the host KV tier before the engine is ready (default: in the background "
    "after start, as q36 does; lookups miss until it is ready). The simple connectors always pin at start",
)
HOST_KV_UNION = define(
    "VLLM_Q36_HOST_KV_UNION",
    "'simple-lazy': union lookups across device and host (vllm/q36/kv_capacity/mend.py): a miss that device + host "
    "hold together (a path with blocks on both tiers, to a GDN state) is mended: the path's device-only blocks from "
    "the device hit on are stored to the host and the request deferred until it loads them from there as an ordinary "
    "host hit; off = nightly's lookup (the host only continues the device's hybrid hit)",
    default=True,
)
HOST_KV_DIVERGENT = define(
    "VLLM_Q36_HOST_KV_DIVERGENT",
    'Configure host kv divergent.',
)
HOST_KV_COSTORE = define(
    "VLLM_Q36_HOST_KV_COSTORE",
    'Configure host kv costore.',
)
HOST_KV_PROMOTE = define(
    "VLLM_Q36_HOST_KV_PROMOTE",
    "'simple-lazy': q36's unified lookup (vllm/q36/kv_capacity/promote.py): a prefix lookup walks device and host "
    "together (per block, whichever tier holds it, to a GDN state on either tier); when that reaches deeper than the "
    "device hit and nightly's host continuation, only the blocks the device lacks are copied host-to-device into new "
    "device blocks that join the device prefix cache, and the request is deferred until they land, then hits on the "
    "device (q36 admit: load_kv / restore_ckpt of the missing nodes). Replaces mending (VLLM_Q36_HOST_KV_UNION) when on",
)
HOST_KV_PROMOTE_MIN = define(
    "VLLM_Q36_HOST_KV_PROMOTE_MIN",
    "VLLM_Q36_HOST_KV_PROMOTE: least gain in tokens (union hit over the device hit and nightly's host continuation) "
    "for which a lookup promotes and defers the request",
    default=1536,
    parse=_int,
)
HOST_KV_PREFETCH = define(
    "VLLM_Q36_HOST_KV_PREFETCH",
    "with VLLM_Q36_HOST_KV_PROMOTE: N > 0 lets waiting requests start their host-tier copies while the running batch "
    "is full (nightly's --max-num-inflight-kv-loads, set to N where the command line sets none, with every request "
    "a possible async load), so a request whose path needs host blocks finds it on the device when a slot frees. q36 "
    "copies in the step that admits (pre-ops) or the one before it runs (post-ops); vLLM's copies land 2-3 steps after "
    "the lookup. 0 = off",
    default=0,
    parse=_int,
)
HOST_KV_KEEP_RANK = define(
    "VLLM_Q36_HOST_KV_KEEP_RANK",
    "'simple-lazy': a block the lazy store copied to the host goes back to its place in the device free queue (before "
    "the free block that followed it when it was picked) instead of to the front: eviction keeps q36's rank (last use, "
    "a prefix never before its tail) whether or not a block has a host copy. Nightly puts stored blocks first, so a "
    "path's prefix, stored now, leaves the device before its tail, which had a host copy already (e.g. promoted): a "
    "hole (connector.py LazyWindow)",
)
HOST_KV_DIAG = define(
    "VLLM_Q36_HOST_KV_DIAG",
    "'simple-lazy': classify prefix misses of >= 8K tokens by where the prefix went (split across device and host, "
    "no GDN state, evicted, never seen on this engine) and log them every 30 s (vllm/q36/kv_capacity/diag.py)",
)
HOST_KV_DIAG_MIN = define(
    "VLLM_Q36_HOST_KV_DIAG_MIN",
    "VLLM_Q36_HOST_KV_DIAG: least missed tokens of a lookup that the diagnostic classifies",
    default=8192,
    parse=_int,
)
HOST_KV_STOCK_STEPS = define(
    "VLLM_Q36_HOST_KV_STOCK_STEPS",
    "debug: with a host tier, run decode steps stock instead of as whole-step graphs (launch-graph's whole-step "
    "graphs otherwise drive the connector's pre / post forward hooks around the replay)",
)
HOST_KV_NO_CO_STALE = define(
    "VLLM_Q36_HOST_KV_NO_CO_STALE",
    "q36:port-kern -- skip already-deprioritized (superseded) GDN state blocks during LazyWindow co-storing so "
    "superseded states do not consume host KV tier capacity",
)
