# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

logger = init_logger(__name__)

PROMO_PREFIX = "q36promo:"
STALE_STEPS = 256
MAX_PINNED_FRACTION = 1 / 16
MAX_DEFERS = 1024
COUNTS = ("lookups", "promotions", "blocks", "fa_blocks", "reused", "holes", "state_only", "gain_tokens", "defers",
          "no_room", "stale", "abandoned", "nightly", "short", "covered", "errors")
MAX_ERRORS = 8

class TierUnionPool:

    def __init__(self, gpu: Any, cpu: Any):
        self.gpu, self.cpu = gpu, cpu
        self.hash_block_size = gpu.hash_block_size
        self.null_block = gpu.null_block
        self._g = gpu.cached_block_hash_to_block
        self._c = cpu.cached_block_hash_to_block

    def get_cached_block(self, block_hash: Any, kv_cache_group_ids: list[int]) -> list[Any] | None:
        out = []
        for gid in kv_cache_group_ids:
            key = make_block_hash_with_group_id(block_hash, gid)
            blk = self._g.get_one_block(key)
            if blk is None:
                blk = self._c.get_one_block(key)
                if blk is None:
                    return None
            out.append(blk)
        return out

def die_stripe(kv_cache_config: Any) -> Any:

    from vllm.q36.flags_attention_kv import DIE_LOCAL_KV

    if not DIE_LOCAL_KV or kv_cache_config is None:
        return 0
    from vllm.q36.attention_kv.die_local import stripe_blocks

    for group in kv_cache_config.kv_cache_groups:
        specs = list(group.kv_cache_specs.values())
        if any(hasattr(sp, "num_kv_heads") for sp in specs):
            return stripe_blocks(max(sp.page_size_bytes for sp in specs))
    return 0

def hybrid_hit(coord: Any, pool: Any, block_hashes: Any, max_length: int,
               num_request_tokens: int) -> tuple[list[list[Any]], int]:

    groups = coord.attention_groups
    align = coord._cache_hit_alignment_tokens
    num_groups = len(coord.kv_cache_config.kv_cache_groups)
    by_group: list[list[Any] | None] = [None] * num_groups
    hit = max_length
    simple = len(groups) == 2 and issubclass(groups[0].manager_cls, FullAttentionManager)
    while True:
        cur = hit
        for manager_config, block_size, group_ids in groups:
            cls = manager_config.manager_cls
            if issubclass(cls, FullAttentionManager) and by_group[group_ids[0]] is not None:
                continue
            blocks, cur = cls.find_longest_cache_hit(
                block_hashes=block_hashes, max_length=cur, kv_cache_group_ids=list(group_ids), block_pool=pool,
                block_size=block_size, manager_config=manager_config, alignment_tokens=align, dcp_world_size=1,
                num_request_tokens=num_request_tokens)
            for gid, b in zip(group_ids, blocks):
                by_group[gid] = b
        if cur >= hit:
            break
        hit = cur
        if simple:
            break
    for g in groups:
        if not issubclass(g.manager_cls, FullAttentionManager):
            continue
        if getattr(coord.single_type_managers[g.group_ids[0]], "retains_longer_hit", False):
            continue
        n = cdiv(hit, g.block_size)
        for gid in g.group_ids:
            if (b := by_group[gid]) is not None:
                del b[n:]
    return [b if b is not None else [] for b in by_group], hit

@dataclass
class Promotion:
    req_id: str
    gpu_ids: list[int]
    cpu_ids: list[int]

    keys: list[list[tuple[Any, int | None]]]
    pins: list[Any]
    event: int | None = None
    done: bool = False
    abandoned: bool = False
    done_step: int = 0
    defers: int = 0
    cpu_blocks: list[Any] = field(default_factory=list)

class Promoter:

    def __init__(self, sm: Any, min_tokens: int, stripe: Any = 0):
        self.sm = sm
        self.min_tokens = max(1, int(min_tokens))
        self.stripe = stripe
        self.coord = sm.cpu_coordinator
        self.fa_groups = {gid for g in self.coord.attention_groups
                          if issubclass(g.manager_cls, FullAttentionManager) for gid in g.group_ids}
        self.by_req: dict[str, Promotion] = {}
        self.queued: list[Promotion] = []
        self.by_event: dict[int, list[Promotion]] = {}
        self.step = 0
        self.counts = dict.fromkeys(COUNTS, 0)

        self.recent: deque[tuple] = deque(maxlen=64)
        self._wrap()
        logger.info("q36 host KV tier: promotion of host blocks into the device prefix cache (union lookups across "
                    "device and host, only missing blocks copied; min gain %d tokens%s)", self.min_tokens,
                    f", die-striped full-attention blocks ({int(stripe)} per run)" if stripe else "")

    def _wrap(self) -> None:
        sm = self.sm
        lookup, after_alloc = sm.get_num_new_matched_tokens, sm.update_state_after_alloc
        build, update, finished, reset = (sm.build_connector_meta, sm.update_connector_output, sm.request_finished,
                                          sm.reset)

        def get_num_new_matched_tokens(request: Any, num_computed_tokens: int) -> Any:
            p = self.by_req.get(request.request_id)
            if p is not None and not p.done:
                p.defers += 1
                self.counts["defers"] += 1
                if p.defers <= MAX_DEFERS:
                    return None, False

                logger.warning("q36 host KV tier: promotion for %s not landed after %d lookups; not waiting",
                               request.request_id, p.defers)
                p.abandoned = True
                del self.by_req[p.req_id]
                return lookup(request, num_computed_tokens)
            out = lookup(request, num_computed_tokens)
            if p is not None or out[0] is None or getattr(request, "skip_reading_external_kv", False):
                return out
            try:
                return self.lookup(request, num_computed_tokens, out)
            except Exception:

                self.counts["errors"] += 1
                if self.counts["errors"] >= MAX_ERRORS:
                    logger.exception("q36 host KV tier: promotion lookup failed (%d times); promotion disabled",
                                     self.counts["errors"])
                    sm.get_num_new_matched_tokens = lookup
                else:
                    logger.exception("q36 host KV tier: promotion lookup failed; this request keeps nightly's lookup")
                return out

        def update_state_after_alloc(request: Any, blocks: Any, num_external_tokens: int) -> Any:
            p = self.by_req.get(request.request_id)
            if p is not None and p.done:
                self._release(p)
            return after_alloc(request, blocks, num_external_tokens)

        def build_connector_meta(scheduler_output: Any) -> Any:
            meta = build(scheduler_output)
            self.step += 1
            if self.queued:
                self._attach(meta)
            if self.step % 64 == 0:
                self._expire()
            return meta

        def update_connector_output(connector_output: Any) -> Any:
            fr = connector_output.finished_recving
            if fr:
                mine = [r for r in fr if isinstance(r, str) and r.startswith(PROMO_PREFIX)]
                if mine:
                    connector_output.finished_recving = {r for r in fr if r not in mine} or None
                    for r in mine:
                        self._complete(int(r[len(PROMO_PREFIX):]))
            return update(connector_output)

        def request_finished(request: Any, block_ids: Any) -> Any:
            p = self.by_req.get(request.request_id)
            if p is not None:
                if p.done:
                    self._release(p)
                else:
                    p.abandoned = True
            return finished(request, block_ids)

        def reset_() -> Any:
            for p in [p for p in self.by_req.values() if p.done]:
                self._release(p)
            return reset()

        sm.get_num_new_matched_tokens = get_num_new_matched_tokens
        sm.update_state_after_alloc = update_state_after_alloc
        sm.build_connector_meta = build_connector_meta
        sm.update_connector_output = update_connector_output
        sm.request_finished = request_finished
        sm.reset = reset_

    def lookup(self, request: Any, num_computed_tokens: int, out: tuple[Any, bool]) -> Any:
        sm = self.sm
        gpu, cpu = sm._gpu_block_pool, sm.cpu_block_pool
        if gpu is None:
            return out
        n_tokens = request.num_tokens
        max_len = n_tokens - 1
        if max_len - num_computed_tokens < self.min_tokens:
            return out
        hashes = request.block_hashes
        self.counts["lookups"] += 1
        uni_blocks, uni = hybrid_hit(self.coord, TierUnionPool(gpu, cpu), hashes, max_len, n_tokens)
        rid = request.request_id
        if uni - num_computed_tokens < self.min_tokens:
            self.counts["short"] += 1
            self.recent.append((rid, num_computed_tokens, uni, None, 0, 0, "short"))
            return out
        _, dev = hybrid_hit(self.coord, gpu, hashes, max_len, n_tokens)
        if uni - dev < self.min_tokens:
            self.counts["covered"] += 1
            self.recent.append((rid, num_computed_tokens, uni, dev, 0, 0, "covered"))
            return out
        gpu_self = gpu._weak_self
        pins: list[Any] = []
        promote: list[tuple[int, int, Any]] = []
        holes = False
        for gid, blocks in enumerate(uni_blocks):
            seen_host = False
            for pos, blk in enumerate(blocks):
                if blk.is_null:
                    continue
                if blk.pool is gpu_self:
                    pins.append(blk)
                    if seen_host and gid in self.fa_groups:
                        holes = True
                else:
                    promote.append((gid, pos, blk))
                    seen_host = True
        if not promote:
            self.recent.append((rid, num_computed_tokens, uni, dev, 0, len(pins), "device"))
            return out
        reach = num_computed_tokens + (out[0] or 0)
        if uni - reach < self.min_tokens:

            pending = sm._pending_cpu_hits.get(request.request_id)
            n_nightly = sum(1 for grp in pending[0] for b in grp if not b.is_null) if pending is not None else 0
            if not out[0] or len(promote) >= n_nightly:
                self.counts["nightly"] += 1
                self.recent.append((rid, num_computed_tokens, uni, dev, len(promote), len(pins), "nightly"))
                return out
        if self.pinned_blocks() + len(pins) + len(promote) > max(256, gpu.num_gpu_blocks * MAX_PINNED_FRACTION):
            self.counts["no_room"] += 1
            self.recent.append((rid, num_computed_tokens, uni, dev, len(promote), len(pins), "pin cap"))
            return out
        in_queue = sum(1 for b in pins if b.ref_cnt == 0)
        if gpu.get_num_free_blocks() - in_queue - len(promote) < 16 + len(promote):
            self.counts["no_room"] += 1
            self.recent.append((rid, num_computed_tokens, uni, dev, len(promote), len(pins), "no room"))
            return out

        gpu.touch(pins)
        host_blocks = [b for _, _, b in promote]
        cpu.touch(host_blocks)
        new_blocks: list[Any] = []
        try:
            self._allocate(gpu, promote, new_blocks)
        except Exception:

            gpu.free_blocks(new_blocks)
            gpu.free_blocks(reversed(pins))
            cpu.free_blocks(host_blocks)
            raise
        keys = []
        cpu_index_by_block = cpu.cached_block_hashes_by_block
        for _, _, hb in promote:
            k = [(hb.block_hash, hb.block_hash_num_tokens)]
            k.extend((h, None) for h in cpu_index_by_block.get(hb.block_id, ()))
            keys.append(k)
        p = Promotion(req_id=request.request_id, gpu_ids=[b.block_id for b in new_blocks],
                      cpu_ids=[b.block_id for b in host_blocks], keys=keys, pins=pins + new_blocks,
                      cpu_blocks=host_blocks)
        self.by_req[request.request_id] = p
        self.queued.append(p)
        self.recent.append((rid, num_computed_tokens, uni, dev, len(promote), len(pins), "promoted"))
        c = self.counts
        c["promotions"] += 1
        c["blocks"] += len(new_blocks)
        c["fa_blocks"] += sum(1 for gid, _, _ in promote if gid in self.fa_groups)
        c["gain_tokens"] += uni - dev
        c["reused"] += len(pins)
        c["holes"] += int(holes)
        c["state_only"] += int(all(gid not in self.fa_groups for gid, _, _ in promote))
        c["defers"] += 1

        if (stale := sm._pending_cpu_hits.pop(request.request_id, None)) is not None:
            sm._free_pending_cpu_hit(stale)
        return None, False

    def _allocate(self, gpu: Any, promote: list[tuple[int, int, Any]], out: list[Any]) -> list[Any]:

        if not self.stripe:
            out.extend(gpu.get_new_blocks(len(promote)))
            return out
        from vllm.q36.attention_kv.die_local import get_new_blocks_striped

        i = 0
        while i < len(promote):
            gid, pos, _ = promote[i]
            if gid not in self.fa_groups:
                out.extend(gpu.get_new_blocks(1))
                i += 1
                continue
            j = i + 1
            while j < len(promote) and promote[j][0] == gid and promote[j][1] == promote[j - 1][1] + 1:
                j += 1
            out.extend(get_new_blocks_striped(gpu, j - i, pos, self.stripe))
            i = j
        return out

    def _attach(self, meta: Any) -> None:
        sm = self.sm
        if meta.load_event < 0:
            meta.load_event = sm._load_event_counter
            sm._load_event_counter += 1
        idx = meta.load_event
        for p in self.queued:
            meta.load_gpu_blocks.extend(p.gpu_ids)
            meta.load_cpu_blocks.extend(p.cpu_ids)
            p.event = idx
        self.by_event.setdefault(idx, []).extend(self.queued)
        self.queued = []
        syn = f"{PROMO_PREFIX}{idx}"
        reqs = sm._load_event_to_reqs.setdefault(idx, [])
        if syn not in reqs:
            reqs.append(syn)
        meta.load_event_to_reqs = {e: list(r) for e, r in sm._load_event_to_reqs.items()}

    def _complete(self, idx: int) -> None:
        sm = self.sm
        reqs = sm._load_event_to_reqs.get(idx)
        if reqs is not None:
            syn = f"{PROMO_PREFIX}{idx}"
            if syn in reqs:
                reqs.remove(syn)
            if not reqs:
                sm._load_event_to_reqs.pop(idx, None)
        gpu, cpu = sm._gpu_block_pool, sm.cpu_block_pool
        for p in self.by_event.pop(idx, []):
            for bid, keys in zip(p.gpu_ids, p.keys):
                blk = gpu.blocks[bid]
                for n, (key, num_tokens) in enumerate(keys):
                    gpu._insert_block_hash(key, blk, num_tokens=num_tokens if n == 0 else None)
            cpu.free_blocks(reversed(p.cpu_blocks))
            p.cpu_blocks = []
            p.done = True
            p.done_step = self.step
            if p.abandoned:
                self._release(p)

    def _release(self, p: Promotion) -> None:
        if self.by_req.get(p.req_id) is p:
            del self.by_req[p.req_id]
        if p.pins:

            self.sm._gpu_block_pool.free_blocks(reversed(p.pins))
            p.pins = []
        if p.abandoned:
            self.counts["abandoned"] += 1

    def _expire(self) -> None:
        for p in [p for p in self.by_req.values() if p.done and self.step - p.done_step > STALE_STEPS]:
            self.counts["stale"] += 1
            self._release(p)

    def pinned_blocks(self) -> int:
        return sum(len(p.pins) for p in self.by_req.values())

    def residency(self) -> str:

        out = []
        for name, pool in (("device", self.sm._gpu_block_pool), ("host", self.sm.cpu_block_pool)):
            if pool is None:
                continue
            fa = st = 0
            for key in pool.cached_block_hash_to_block._cache:
                if int.from_bytes(key[-4:], "big") in self.fa_groups:
                    fa += 1
                else:
                    st += 1
            out.append(f"{name} {fa} full-attention + {st} GDN-state keys of {pool.num_gpu_blocks} blocks "
                       f"({pool.get_num_free_blocks()} free or evictable)")
        return "; ".join(out)
