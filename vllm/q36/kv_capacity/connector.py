# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import deque
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import SimpleCPUOffloadConnector
from vllm.logger import init_logger
from vllm.q36.flags_kv_capacity import (
    HOST_KV_COSTORE,
    HOST_KV_DIAG,
    HOST_KV_DIVERGENT,
    HOST_KV_KEEP_RANK,
    HOST_KV_NO_CO_STALE,
    HOST_KV_PREFETCH,
    HOST_KV_PROMOTE,
    HOST_KV_PROMOTE_MIN,
    HOST_KV_UNION,
    HOST_KV_WINDOW_MAX,
)
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id, make_block_hash_with_group_id

logger = init_logger(__name__)

LOG_INTERVAL_S = 30.0
HISTORY_STEPS = 64

def _insert_before(q: Any, block: Any, anchor: Any) -> None:

    prev = anchor.prev_free_block
    block.prev_free_block = prev
    block.next_free_block = anchor
    prev.next_free_block = block
    anchor.prev_free_block = block
    q.num_free_blocks += 1
    if q._cached_head is anchor:
        q._cached_head = block

class LazyWindow:

    def __init__(self, sm: Any, cap: int):
        self.sm = sm
        self.base = int(sm._target_free)
        self.cap = max(self.base, cap)
        self.alloc_hist: deque[int] = deque(maxlen=HISTORY_STEPS)
        self.step_alloc = 0
        self.counts = {"allocated": 0, "evicted": 0, "lost": 0, "stale_dropped": 0, "stored": 0, "co_stored": 0,
                       "co_stale": 0, "mend_stored": 0, "steps": 0, "c0_dropped": 0}
        self.union = bool(HOST_KV_COSTORE)
        self.no_co_stale = bool(HOST_KV_NO_CO_STALE)
        self.mender: Any = None
        self.promoter: Any = None
        self.policy: Any = None
        self.backup: Any = None
        self._promote_last: dict[str, int] = {}
        self.groups = list(getattr(sm, "prefix_cacheable_group_ids", ()) or ())
        self.max_window = self.base
        self._mend_last: dict[str, int] = {}
        self.stale: set[int] = set()

        self.keep_rank = bool(HOST_KV_KEEP_RANK)
        self.anchors: dict[int, tuple[Any, Any]] = {}
        self._logged_at = time.monotonic()
        self._last = dict(self.counts)
        bind = sm.bind_gpu_block_pool

        def bind_gpu_block_pool(pool: Any) -> None:
            bind(pool)
            self._wrap_pool(pool)

        def prepare_lazy_store_specs() -> Any:
            self._resize()
            out = self.backup.prepare() if self.backup is not None else self._lazy_store_specs()
            self.counts["stored"] += len(out[0])
            self._maybe_log()
            return out

        sm.bind_gpu_block_pool = bind_gpu_block_pool
        sm._prepare_lazy_store_specs = prepare_lazy_store_specs
        if getattr(sm, "_gpu_block_pool", None) is not None:
            self._wrap_pool(sm._gpu_block_pool)

    def _wrap_pool(self, pool: Any) -> None:
        if getattr(pool, "_q36_window", None) is self:
            return
        pool._q36_window = self
        get_new_blocks, evict = pool.get_new_blocks, pool._maybe_evict_cached_block
        deprioritize, touch = pool.deprioritize_blocks, pool.touch
        cpu_index = self.sm.cpu_block_pool.cached_block_hash_to_block

        def counted_get_new_blocks(num_blocks: int) -> Any:
            self.step_alloc += num_blocks
            return get_new_blocks(num_blocks)

        stale = self.stale

        def counted_evict(block: Any) -> bool:
            h = block.block_hash
            was_stale = block.block_id in stale
            if was_stale:
                stale.discard(block.block_id)
            if h is not None:
                self.counts["evicted"] += 1
                if was_stale:
                    self.counts["stale_dropped"] += 1
                elif cpu_index.get_one_block(h) is None:
                    pol = self.policy
                    if pol is not None and pol.is_c0_drop(block):
                        self.counts["c0_dropped"] += 1
                    elif pol is None or not pol.is_sync_copied(block):
                        self.counts["lost"] += 1
            return evict(block)

        def tagged_deprioritize(blocks: Any) -> None:
            blocks = list(blocks)
            for b in blocks:
                if b.ref_cnt == 0:
                    stale.add(b.block_id)
            deprioritize(blocks)

        def untagging_touch(blocks: Any) -> None:
            if stale:
                for b in blocks:
                    stale.discard(b.block_id)
            touch(blocks)

        if self.keep_rank:
            free_blocks = pool.free_blocks
            anchors, me = self.anchors, pool._weak_self
            q = pool.free_block_queue

            def ranked_free_blocks(ordered_blocks: Any, evict_first: bool = False) -> None:
                if not evict_first or not anchors:
                    return free_blocks(ordered_blocks, evict_first=evict_first)
                rest = []
                for b in ordered_blocks:
                    a = anchors.pop(b.block_id, None)
                    if a is None or b.is_null or b.pool is not me:
                        rest.append(b)
                        continue
                    b.ref_cnt -= 1
                    if b.ref_cnt:
                        continue
                    anchor, h = a
                    if anchor is None:
                        q.append_n([b])
                    elif anchor.ref_cnt == 0 and anchor.prev_free_block is not None and anchor.block_hash == h:
                        _insert_before(q, b, anchor)
                    else:
                        q.prepend_n([b])
                if rest:
                    free_blocks(rest, evict_first=True)

            pool.free_blocks = ranked_free_blocks
        pool.get_new_blocks = counted_get_new_blocks
        pool._maybe_evict_cached_block = counted_evict
        pool.deprioritize_blocks = tagged_deprioritize
        pool.touch = untagging_touch

    def _lazy_store_specs(self) -> Any:

        sm = self.sm
        gpu_pool = sm._gpu_block_pool
        if gpu_pool is None or sm._target_free <= 0:
            return [], [], [], None
        free_queue = gpu_pool.free_block_queue
        cpu_pool = sm.cpu_block_pool
        cpu_index = cpu_pool.cached_block_hash_to_block
        num_cpu_free = cpu_pool.get_num_free_blocks()
        cached_head = getattr(free_queue, "_cached_head", None)
        in_cached = False
        gpu_ids: list[int] = []
        chosen: set[int] = set()
        pinned: list[int] = []
        if self.mender is not None:
            for bid in self.mender.take_pending(num_cpu_free):
                blk = gpu_pool.blocks[bid]
                if blk.block_hash is None or cpu_index.get_one_block(blk.block_hash) is not None:
                    gpu_pool.free_blocks([blk], evict_first=True)
                    self.mender.stored([bid])
                    continue
                pinned.append(bid)
                chosen.add(bid)
            num_cpu_free -= len(pinned)
            self.counts["mend_stored"] += len(pinned)
        target = sm._target_free
        gpu_index = gpu_pool.cached_block_hash_to_block
        groups = self.groups if self.union and len(self.groups) > 1 else ()
        stale = self.stale
        keep_rank, anchors = self.keep_rank, self.anchors
        waiting: list[int] = []
        stop = None
        for covered, node in enumerate(free_queue.iter_blocks_after(None)):
            if covered >= target or len(gpu_ids) >= num_cpu_free:
                stop = node
                break
            if node is cached_head:
                in_cached = True
            if not in_cached or node.is_null:
                continue
            bhash = node.block_hash
            if bhash is None or node.block_id in chosen or cpu_index.get_one_block(bhash) is not None:
                if keep_rank and waiting:
                    for bid in waiting:
                        anchors[bid] = (node, node.block_hash)
                    waiting.clear()
                continue
            gpu_ids.append(node.block_id)
            chosen.add(node.block_id)
            if keep_rank:
                waiting.append(node.block_id)
            if not groups:
                continue

            raw, own = get_block_hash(bhash), get_group_id(bhash)
            for g in groups:
                if g == own:
                    continue
                gh = make_block_hash_with_group_id(raw, g)
                blk = gpu_index.get_one_block(gh)

                if (blk is None or blk.is_null or blk.block_id in chosen
                        or (self.no_co_stale and blk.block_id in stale)
                        or cpu_index.get_one_block(gh) is not None or len(gpu_ids) >= num_cpu_free):
                    continue
                gpu_ids.append(blk.block_id)
                chosen.add(blk.block_id)
                self.counts["co_stored"] += 1
                if blk.block_id in stale:
                    self.counts["co_stale"] += 1
        if keep_rank and waiting:
            tail = free_queue.fake_free_list_tail
            anchor = stop if stop is not None and stop is not tail else None
            for bid in waiting:
                anchors[bid] = (anchor, None if anchor is None else anchor.block_hash)
        if gpu_ids:

            gpu_pool.touch([gpu_pool.blocks[bid] for bid in gpu_ids])
        gpu_ids = pinned + gpu_ids
        tree = self.policy.tree if self.policy is not None else None
        if tree is not None:
            tree.cause = "host_lru"
        try:
            cpu_ids = [blk.block_id for blk in cpu_pool.get_new_blocks(len(gpu_ids))] if gpu_ids else []
        finally:
            if tree is not None:
                tree.cause = "other"
        return gpu_ids, cpu_ids, [], None

    def _resize(self) -> None:
        self.counts["steps"] += 1
        self.counts["allocated"] += self.step_alloc
        self.alloc_hist.append(self.step_alloc)
        self.step_alloc = 0
        target = min(self.cap, max(self.base, 2 * max(self.alloc_hist)))
        self.sm._target_free = target
        self.max_window = max(self.max_window, target)

    def _mend_log(self) -> str:
        m = self.mender
        if m is None:
            return ""
        d = {k: v - self._mend_last.get(k, 0) for k, v in m.counts.items()}
        self._mend_last = dict(m.counts)
        return (f"; mended {d['mends']} split prefixes ({d['blocks']} blocks pinned, {d['defers']} deferred lookups, "
                f"{d['gave_up']} given up)")

    def _promote_log(self) -> str:
        p = self.promoter
        if p is None:
            return ""
        d = {k: v - self._promote_last.get(k, 0) for k, v in p.counts.items()}
        self._promote_last = dict(p.counts)
        return (f"; promoted {d['promotions']} paths ({d['blocks']} host blocks copied, {d['fa_blocks']} of them "
                f"full-attention, {d['reused']} device blocks reused, {d['gain_tokens']} hit tokens gained, "
                f"{d['holes']} with holes, {d['state_only']} GDN state only; {d['lookups']} union lookups, "
                f"{d['defers']} deferred, {d['nightly']} left to nightly, {d['no_room']} without device room, "
                f"{d['stale']} stale, {d['abandoned']} abandoned, {d['errors']} failed; {p.pinned_blocks()} blocks pinned now; "
                f"{p.residency()})")

    def _ht3_log(self, d: dict) -> str:
        out = ""
        if self.policy is not None:
            out += f"; {d['c0_dropped']} class-0 blocks dropped" + self.policy.log_line()
        if self.backup is not None:
            out += self.backup.log_line()
        return out

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        d = {k: v - self._last[k] for k, v in self.counts.items()}
        if d["allocated"] or d["evicted"]:
            logger.info(
                "q36 host KV tier, last %.0f s: %d steps, %d device blocks allocated, %d cached blocks evicted (%d "
                "superseded GDN states dropped, %d others without a host copy: lost), %d stored (%d with their "
                "full-attention block, %d of them superseded; %d for mended paths); store window %d blocks (max "
                "%d, nightly's %d)%s",
                now - self._logged_at, d["steps"], d["allocated"], d["evicted"], d["stale_dropped"], d["lost"],
                d["stored"], d["co_stored"], d["co_stale"], d["mend_stored"],
                self.sm._target_free, self.max_window, self.base,
                self._mend_log() + self._promote_log() + self._ht3_log(d),
            )
        self._last = dict(self.counts)
        self._logged_at = now

class Q36HostTierConnector(SimpleCPUOffloadConnector):

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:

        return bool(HOST_KV_DIVERGENT) and getattr(self, "q36_window", None) is not None

    def may_load_async(self, request: Any) -> bool:

        return self.q36_prefetch or super().may_load_async(request)

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any):
        super().__init__(vllm_config, role, kv_cache_config)
        self.q36_prefetch = False
        self.q36_window: LazyWindow | None = None
        sm = self.scheduler_manager
        if sm is not None and getattr(sm, "_lazy_mode", False):
            self.q36_window = LazyWindow(sm, int(HOST_KV_WINDOW_MAX.get()))
            logger.info("q36 host KV tier: lazy store window from %d blocks (nightly's) up to %d, following "
                        "per-step allocations", self.q36_window.base, self.q36_window.cap)
        if sm is not None and self.q36_window is not None and HOST_KV_PROMOTE:
            from vllm.q36.kv_capacity.promote import Promoter, die_stripe

            self.q36_window.promoter = Promoter(sm, int(HOST_KV_PROMOTE_MIN.get()), die_stripe(kv_cache_config))
            self.q36_prefetch = int(HOST_KV_PREFETCH.get() or 0) > 0
        elif sm is not None and self.q36_window is not None and HOST_KV_UNION:
            from vllm.q36.kv_capacity.mend import Mender

            mender = Mender(sm)
            self.q36_window.mender = mender
            complete, release = sm._process_store_completion, sm._release_transfer_refs

            def process_store_completion(gpu_block_ids: Any, *args: Any, **kwargs: Any) -> Any:
                out = complete(gpu_block_ids, *args, **kwargs)
                mender.stored(gpu_block_ids)
                return out

            def release_transfer_refs(transfer: Any) -> Any:
                out = release(transfer)
                mender.stored(transfer.gpu_block_ids)
                return out

            sm._process_store_completion = process_store_completion
            sm._release_transfer_refs = release_transfer_refs

        if sm is not None and self.q36_window is not None:
            from vllm.q36.kv_capacity import backup, evict_rank

            pol = evict_rank.install(sm, self.q36_window)
            if pol is not None:
                self.q36_window.policy = pol
                self.q36_window.backup = backup.install(sm, pol, self.q36_window)
        if self.worker_handler is not None:
            from vllm.q36.flags_host_tier3 import HOST_EVICT_RANK, HOST_KV_BACKUP, HOST_KV_BACKUP_SYNC_EVICT

            if HOST_EVICT_RANK and HOST_KV_BACKUP and HOST_KV_BACKUP_SYNC_EVICT:
                from vllm.q36.kv_capacity.backup import wrap_worker

                wrap_worker(self.worker_handler)
        if sm is not None and HOST_KV_DIAG:
            from vllm.q36.kv_capacity.diag import MissDiag

            self.q36_diag = MissDiag(sm, self.q36_window)
        from vllm.q36.flags_gdn_ckpt import CKPT_STORE

        if CKPT_STORE:
            from vllm.q36.ckpt_store.hooks import attach_connector

            attach_connector(self)
