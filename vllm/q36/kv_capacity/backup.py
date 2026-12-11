# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import heapq
import math
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

COUNTS = ("backups", "backup_refused", "sync", "sync_refused", "victims", "host_replaced", "host_c0_replaced")

class Backup:
    def __init__(self, sm: Any, policy: Any, window: Any, *, scan: int, min_mib: int, rate: float, sync: bool,
                 no_demote: bool, ckpt_fraction: float = 0.0):
        self.sm, self.policy, self.window = sm, policy, window
        self.cpu = sm.cpu_block_pool

        F = int(getattr(getattr(policy, "tree", None), "F", 1) or 1)
        self.scan = max(1, math.ceil(scan / F))
        self.rate = float(rate)
        self.sync = sync
        self.no_demote = no_demote

        self.block_bytes = self._block_bytes(sm)
        self.min_blocks = max(1, math.ceil(min_mib * (1 << 20) / self.block_bytes)) if self.block_bytes > 1 else 16
        self.tick = 0
        self.dev_tick: dict[int, int] = {}
        self.host_tick: dict[int, int] = {}

        self.heaps: dict[str, list[tuple[int, int]]] = {"kv": [], "ck": []}
        self.heap = self.heaps["kv"]
        n_cpu = max(0, len(self.cpu.blocks) - 1)
        self.split = ckpt_fraction > 0
        self.quota = {"ck": int(ckpt_fraction * n_cpu), "kv": n_cpu - int(ckpt_fraction * n_cpu)}
        self.used = {"kv": 0, "ck": 0}
        self.host_kind: dict[int, str] = {}
        self.st_groups = set(getattr(policy, "st_groups", ()) or ())
        self.ema = 0.0
        self.victims = 0
        self.pending_sync: list[tuple[int, int, list[tuple[Any, Any]], int]] = []
        self.sync_now: set[int] = set()
        self.sync_by_event: dict[int, list[tuple[int, int, list[tuple[Any, Any]], int]]] = {}
        self.counts = {k: 0 for k in COUNTS}
        self._last = dict(self.counts)
        self._wrap_cpu()
        self._wrap_sm()
        logger.info("q36 host backups (VLLM_Q36_HOST_KV_BACKUP): window %d, at least %d blocks (%d B each) per step, "
                    "%.1fx the class-1 eviction rate; evict-to-host copies %s; no demotion of evictable copies %s; "
                    "host blocks for GDN states %s", self.scan, self.min_blocks, self.block_bytes, self.rate, sync,
                    no_demote, self.quota["ck"] if self.split else "shared")

    @staticmethod
    def _block_bytes(sm: Any) -> int:
        try:
            from vllm.q36.flags_kv_capacity import HOST_KV_GIB

            gib = HOST_KV_GIB.get()
            n = int(getattr(sm, "num_cpu_blocks", 0) or 0)
            if isinstance(gib, float) and gib > 0 and n > 0:
                return max(1, int(gib * (1 << 30)) // n)
        except Exception:  # pragma: no cover - flags module missing
            pass
        cfg = sm.kv_cache_config
        nb = max(1, int(getattr(cfg, "num_blocks", 0) or 1))
        seen: set[int] = set()
        total = 0
        for t in getattr(cfg, "kv_cache_tensors", None) or []:
            if id(t) in seen:
                continue
            seen.add(id(t))
            total += int(t.size)
        return max(1, total // nb)

    def _next(self) -> int:
        self.tick += 1
        return self.tick

    def kind(self, hg: Any) -> str:

        if not self.split or hg is None:
            return "kv"
        from vllm.v1.core.kv_cache_utils import get_group_id

        return "ck" if get_group_id(hg) in self.st_groups else "kv"

    def _push(self, bid: int, t: int) -> None:
        h = self.heaps[self.host_kind.get(bid, "kv")]
        heapq.heappush(h, (t, bid))
        if len(h) > 4 * len(self.cpu.blocks) + 1024:
            self._rebuild_heaps()

    def _rebuild_heaps(self) -> None:
        hs: dict[str, list[tuple[int, int]]] = {"kv": [], "ck": []}
        for i, t in self.host_tick.items():
            b = self.cpu.blocks[i]
            if b.ref_cnt == 0 and b.prev_free_block is not None and b.block_hash is not None:
                hs[self.host_kind.get(i, "kv")].append((t, i))
        for h in hs.values():
            heapq.heapify(h)
        self.heaps = hs
        self.heap = hs["kv"]

    def _claim(self, bid: int, kind: str) -> None:
        self._release(bid)
        self.host_kind[bid] = kind
        self.used[kind] += 1

    def _release(self, bid: int) -> None:
        k = self.host_kind.pop(bid, None)
        if k is not None:
            self.used[k] -= 1

    def on_dev_free(self, b: Any, evict_first: bool) -> None:

        if evict_first and b.block_id in self.dev_tick:
            return
        t = self._next()
        self.dev_tick[b.block_id] = t
        hb = self.cpu.cached_block_hash_to_block.get_one_block(b.block_hash)
        if hb is not None:
            self.host_tick[hb.block_id] = t
            if hb.ref_cnt == 0 and hb.prev_free_block is not None:
                self._push(hb.block_id, t)

    def _has_host(self, b: Any) -> bool:
        return self.cpu.cached_block_hash_to_block.get_one_block(b.block_hash) is not None

    def _dev_evictable_copy(self, hb: Any) -> bool:
        gpu = self.policy.gpu
        if gpu is None or hb.block_hash is None:
            return False
        db = gpu.cached_block_hash_to_block.get_one_block(hb.block_hash)
        return db is not None and db.ref_cnt == 0 and db.prev_free_block is not None

    def alloc_host(self, rank: int, backup: bool, kind: str = "kv") -> Any:

        cpu = self.cpu
        q = cpu.free_block_queue
        if q.num_free_blocks <= 0:
            return None
        head = q.fake_free_list_head.next_free_block
        room = not self.split or self.used[kind] < self.quota[kind]
        if room and head is not None and head is not q.fake_free_list_tail and head.block_hash is None:
            q.remove(head)
            head.ref_cnt = 1
            self._claim(head.block_id, kind)
            return head

        z = self.policy.pop_host_c0(lambda hb: not self.split or self.host_kind.get(hb.block_id, "kv") == kind)
        if z is not None:
            q.remove(z)
            tree = self.policy.tree
            tree.cause = "host_c0"
            try:
                self.policy._orig_cpu_evict(z)
            finally:
                tree.cause = "other"
            self.host_tick.pop(z.block_id, None)
            z.ref_cnt = 1
            self._claim(z.block_id, kind)
            self.counts["host_c0_replaced"] += 1
            return z
        heap = self.heaps[kind]
        while heap:
            t, i = heap[0]
            hb = cpu.blocks[i]
            if hb.ref_cnt == 0 and hb.prev_free_block is not None and hb.block_hash is not None \
                    and self.host_tick.get(i) == t and self.host_kind.get(i, "kv") == kind:
                break
            heapq.heappop(heap)
        else:
            if self.split or head is None or head is q.fake_free_list_tail or head.block_hash is None:
                return None
            hb, t = head, self.host_tick.get(head.block_id, 0)
        if t >= rank:
            return None
        if backup and self.no_demote and self._dev_evictable_copy(hb):
            return None
        if heap and heap[0][1] == hb.block_id:
            heapq.heappop(heap)
        q.remove(hb)
        tree = self.policy.tree
        tree.cause = "host_replaced"
        try:
            self.policy._orig_cpu_evict(hb)
        finally:
            tree.cause = "other"
        self.host_tick.pop(hb.block_id, None)
        hb.ref_cnt = 1
        self._claim(hb.block_id, kind)
        self.counts["host_replaced"] += 1
        return hb

    def on_dev_evict(self, b: Any) -> None:

        self.victims += 1
        if not self.sync or self._has_host(b) or not self.policy.backup_ok(b):
            return
        rank = self.dev_tick.get(b.block_id, 0)
        hb = self.alloc_host(rank, backup=False, kind=self.kind(b.block_hash))
        if hb is None:
            self.counts["sync_refused"] += 1
            return
        gpu = self.policy.gpu
        entries = [(b.block_hash, b.block_hash_num_tokens)]
        entries.extend((h, None) for h in gpu.cached_block_hashes_by_block.get(b.block_id, ()))

        tree = self.policy.tree
        for hg, nt in entries:
            tree.insert(hg, hb.block_id, nt, self.policy.hbs, host=True)
        self.pending_sync.append((b.block_id, hb.block_id, entries, rank))
        self.sync_now.add(b.block_id)
        self.counts["sync"] += 1

    def budget(self) -> int:
        self.ema = 0.75 * self.ema + 0.25 * self.victims
        self.victims = 0
        return max(self.min_blocks, math.ceil(self.rate * self.ema))

    def prepare(self) -> tuple[list[int], list[int], list[Any], Any]:

        sm = self.sm
        gpu = sm._gpu_block_pool
        sync, self.pending_sync = self.pending_sync, []
        gpu_ids = [s[0] for s in sync]
        cpu_ids = [s[1] for s in sync]
        if sync:
            self.sync_by_event[sm._store_event_counter] = sync
        if gpu is None:
            return gpu_ids, cpu_ids, [], None
        window = self.window
        mender = getattr(window, "mender", None) if window is not None else None
        if mender is not None:

            cpu_index = self.cpu.cached_block_hash_to_block
            for bid in mender.take_pending(self.cpu.get_num_free_blocks()):
                blk = gpu.blocks[bid]
                hb = None
                if blk.block_hash is not None and cpu_index.get_one_block(blk.block_hash) is None:
                    hb = self.alloc_host(self._next(), backup=False, kind=self.kind(blk.block_hash))
                if hb is None:
                    gpu.free_blocks([blk], evict_first=True)
                    mender.stored([bid])
                    continue
                gpu_ids.append(bid)
                cpu_ids.append(hb.block_id)
                window.counts["mend_stored"] += 1
        want = self.budget()
        q = gpu.free_block_queue
        node = getattr(q, "_cached_head", None)
        tail = q.fake_free_list_tail
        cpu_index = self.cpu.cached_block_hash_to_block
        c0 = self.policy.c0
        anchors = window.anchors if window is not None and window.keep_rank else None
        picked: list[Any] = []
        waiting: list[int] = []
        seen = 0
        while node is not None and node is not tail and seen < self.scan and len(picked) < want:
            nxt = node.next_free_block
            seen += 1
            if node.block_hash is None or node.is_null or node.block_id in c0 \
                    or cpu_index.get_one_block(node.block_hash) is not None or not self.policy.backup_ok(node):
                if anchors is not None and waiting:
                    for bid in waiting:
                        anchors[bid] = (node, node.block_hash)
                    waiting.clear()
                node = nxt
                continue
            hb = self.alloc_host(self.dev_tick.get(node.block_id, 0), backup=True, kind=self.kind(node.block_hash))
            if hb is None:
                self.counts["backup_refused"] += 1
                if anchors is not None and waiting:
                    for bid in waiting:
                        anchors[bid] = (node, node.block_hash)
                    waiting.clear()
                node = nxt
                continue
            picked.append(node)
            cpu_ids.append(hb.block_id)
            waiting.append(node.block_id)
            node = nxt
        if anchors is not None and waiting:
            stop = node if node is not None and node is not tail else None
            for bid in waiting:
                anchors[bid] = (stop, None if stop is None else stop.block_hash)
        if picked:
            gpu.touch(picked)
            gpu_ids.extend(b.block_id for b in picked)
            self.counts["backups"] += len(picked)
        return gpu_ids, cpu_ids, [], None

    def _wrap_cpu(self) -> None:
        cpu = self.cpu
        free_blocks = cpu.free_blocks

        def free_blocks_ranked(ordered_blocks: Any, evict_first: bool = False) -> None:
            blocks = list(ordered_blocks)
            free_blocks(blocks, evict_first=evict_first)
            for hb in blocks:
                if hb.ref_cnt == 0 and hb.block_hash is not None and hb.prev_free_block is not None:

                    t = self._fresh.pop(hb.block_id, None)
                    if t is None:
                        t = self._next()
                    self.host_tick[hb.block_id] = t
                    self._push(hb.block_id, t)
                elif hb.block_hash is None and hb.ref_cnt == 0:
                    self._release(hb.block_id)

        self._fresh: dict[int, int] = {}
        cpu.free_blocks = free_blocks_ranked
        remove = cpu._remove_cached_block_hashes

        def _remove_cached_block_hashes(block: Any) -> Any:
            out = remove(block)
            if out:
                self._release(block.block_id)
            return out

        cpu._remove_cached_block_hashes = _remove_cached_block_hashes

    def _wrap_sm(self) -> None:
        sm = self.sm
        process, build = sm._process_store_event, sm.build_connector_meta
        complete = sm._process_store_completion

        def process_store_completion(gpu_block_ids: Any, cpu_block_ids: Any, *args: Any, **kwargs: Any) -> Any:

            for g, c in zip(gpu_block_ids, cpu_block_ids):
                t = self.dev_tick.get(g)
                if t is not None:
                    self._fresh[c] = t
            return complete(gpu_block_ids, cpu_block_ids, *args, **kwargs)

        def process_store_event(event_idx: int) -> Any:
            sync = self.sync_by_event.pop(event_idx, None)
            if not sync:
                return process(event_idx)
            k = len(sync)
            transfer = sm._store_event_to_blocks.get(event_idx)
            abandoned = transfer is None
            if transfer is None:
                transfer = sm._abandoned_store_event_to_blocks.get(event_idx)
            if transfer is not None:
                del transfer.gpu_block_ids[:k]
                del transfer.cpu_block_ids[:k]
            out = process(event_idx)
            cpu = self.cpu
            tree = self.policy.tree
            for _, c, entries, rank in sync:
                hb = cpu.blocks[c]
                if not abandoned:
                    for hg, nt in entries:
                        cpu._insert_block_hash(hg, hb, num_tokens=nt)
                    self._fresh[c] = rank
                else:
                    for hg, _nt in entries:
                        tree.remove(hg, c, host=True)
                cpu.free_blocks([hb])
            return out

        def build_connector_meta(scheduler_output: Any) -> Any:
            ev = sm._store_event_counter
            out = build(scheduler_output)
            sync = self.sync_by_event.get(ev)
            k = len(sync) if sync and out.store_event == ev else 0
            if sync and not k:
                self.sync_by_event.pop(ev, None)
            out.q36_sync = k
            return out

        sm._process_store_event = process_store_event
        sm._process_store_completion = process_store_completion
        sm.build_connector_meta = build_connector_meta

    def log_line(self) -> str:
        d = {k: v - self._last[k] for k, v in self.counts.items()}
        self._last = dict(self.counts)
        return (f"; backups {d['backups']} ({d['backup_refused']} refused by rank), evict-to-host {d['sync']} "
                f"({d['sync_refused']} dropped), host replaced {d['host_replaced']} ({d['host_c0_replaced']} class 0), "
                f"eviction rate {self.ema:.1f}/step")

def wrap_worker(handler: Any) -> None:

    bind, save, preempt = handler.bind_connector_metadata, handler.wait_for_save, handler.handle_preemptions
    cache: dict[int, Any] = {}
    state: dict[str, Any] = {"ev": None, "stream": None}

    def _params(stream: Any) -> Any:
        h = stream.cuda_stream
        p = cache.get(h)
        if p is None:
            base = handler._backend._store_params
            p = base._replace(stream_handle=h, attrs_idx=ctypes.c_size_t(0), fail_idx=ctypes.c_size_t(0))
            cache[h] = p
        return p

    def _sync(metadata: Any) -> None:
        k = getattr(metadata, "q36_sync", 0)
        if k and not getattr(metadata, "q36_synced", False):
            import torch

            from vllm.v1.simple_kv_offload.cuda_mem_ops import copy_blocks

            _wrap_backend()

            cur = torch.cuda.current_stream()
            s = state["stream"]
            if s is None:
                s = state["stream"] = torch.cuda.Stream()
            before = torch.Event()
            before.record(cur)
            s.wait_event(before)
            copy_blocks(list(metadata.store_gpu_blocks[:k]), list(metadata.store_cpu_blocks[:k]), _params(s))
            done = torch.Event()
            done.record(s)
            cur.wait_event(done)
            metadata.q36_synced = True

            state["ev"] = done

    def _wrap_backend() -> None:
        backend = handler._backend
        if backend is None or getattr(backend, "_q36_sync_wrapped", False):
            return
        launch = backend.launch_copy

        def launch_copy(src_blocks: Any, dst_blocks: Any, is_store: bool, event_idx: int, events_list: Any,
                        wait_event: Any = None) -> None:
            if not is_store and state["ev"] is not None and wait_event is None:
                wait_event, state["ev"] = state["ev"], None
            return launch(src_blocks, dst_blocks, is_store, event_idx, events_list, wait_event)

        backend.launch_copy = launch_copy
        backend._q36_sync_wrapped = True

    def handle_preemptions(metadata: Any) -> None:
        _sync(metadata)
        preempt(metadata)

    def bind_connector_metadata(metadata: Any) -> None:
        _sync(metadata)
        bind(metadata)

    def wait_for_save() -> None:
        meta = handler._connector_metadata
        k = getattr(meta, "q36_sync", 0) if meta is not None else 0
        if not k:
            return save()
        g, c = meta.store_gpu_blocks, meta.store_cpu_blocks
        meta.store_gpu_blocks, meta.store_cpu_blocks = g[k:], c[k:]
        try:
            if meta.store_gpu_blocks:
                return save()

            import torch

            if handler._store_compute_done is None:
                handler._store_compute_done = torch.Event()
            handler._store_compute_done.record(torch.cuda.current_stream())
            handler._backend.launch_copy([], [], is_store=True, event_idx=meta.store_event,
                                         events_list=handler._store_events, wait_event=handler._store_compute_done)
        finally:
            meta.store_gpu_blocks, meta.store_cpu_blocks = g, c

    handler.handle_preemptions = handle_preemptions
    handler.bind_connector_metadata = bind_connector_metadata
    handler.wait_for_save = wait_for_save

def install(sm: Any, policy: Any, window: Any) -> Backup | None:
    from vllm.q36.flags_host_tier3 import (
        HOST_CKPT_FRACTION,
        HOST_KV_BACKUP,
        HOST_KV_BACKUP_MIN_MIB,
        HOST_KV_BACKUP_NO_DEMOTE,
        HOST_KV_BACKUP_RATE,
        HOST_KV_BACKUP_SYNC_EVICT,
        HOST_KV_BACKUP_WINDOW,
    )

    if not HOST_KV_BACKUP or policy is None:
        return None
    bk = Backup(sm, policy, window, scan=int(HOST_KV_BACKUP_WINDOW.get()), min_mib=int(HOST_KV_BACKUP_MIN_MIB.get()),
                rate=float(HOST_KV_BACKUP_RATE.get()), sync=bool(HOST_KV_BACKUP_SYNC_EVICT.get()),
                no_demote=bool(HOST_KV_BACKUP_NO_DEMOTE.get()), ckpt_fraction=float(HOST_CKPT_FRACTION.get()))
    policy.backup = bk
    from vllm.q36.flags_host_tier3 import HOST_EVICT_UNCOVERED

    if HOST_EVICT_UNCOVERED:
        policy.host_c0 = {}
    return bk
