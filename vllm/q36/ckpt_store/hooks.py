# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import time
from typing import Any

from vllm.logger import init_logger
from vllm.q36.ckpt_store import geometry
from vllm.q36.ckpt_store.store import CkptStore
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id, make_block_hash_with_group_id

logger = init_logger(__name__)

LOG_INTERVAL_S = 30.0
STAGE_STEPS = 64
_HOOKS: StoreHooks | None = None

def carve_config(kv_cache_config: Any) -> Any:

    if not geometry.enabled() or not geometry.mamba_groups(kv_cache_config):
        return kv_cache_config
    n = int(kv_cache_config.num_blocks)
    r = geometry.reserved_blocks(n)
    cfg = copy.copy(kv_cache_config)
    cfg.num_blocks = n - r
    cfg._q36_full_num_blocks = n  # type: ignore[attr-defined]
    return cfg

class UnionFAView:

    def __init__(self, gpu: Any, cpu: Any | None):
        self.gpu, self.cpu = gpu, cpu
        self.hash_block_size = gpu.hash_block_size
        self.null_block = gpu.null_block
        self.num_hash_lookahead_tokens = getattr(gpu, "num_hash_lookahead_tokens", 0)

    def get_cached_block(self, block_hash: Any, kv_cache_group_ids: list[int]) -> list[Any] | None:
        out = []
        gi = self.gpu.cached_block_hash_to_block
        ci = self.cpu.cached_block_hash_to_block if self.cpu is not None else None
        for gid in kv_cache_group_ids:
            key = make_block_hash_with_group_id(block_hash, gid)
            blk = gi.get_one_block(key)
            if blk is None and ci is not None:
                blk = ci.get_one_block(key)
            if blk is None:
                return None
            out.append(blk)
        return out

class StoreHooks:
    def __init__(self, kvm: Any):
        from vllm.q36.flags_gdn_ckpt import CKPT_STORE_BACKUP_MIB, CKPT_STORE_BACKUP_WINDOW
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        self.kvm = kvm
        self.coord = kvm.coordinator
        self.pool = kvm.block_pool
        cfg = kvm.kv_cache_config
        full_n = int(getattr(cfg, "_q36_full_num_blocks", cfg.num_blocks))
        self.mamba = [gid for gid, _ in geometry.mamba_groups(cfg)]
        self.mamba_set = set(self.mamba)
        self.hbs = int(self.pool.hash_block_size)
        rec = geometry.record_bytes(cfg)
        num_dev = geometry.num_device_records(cfg, full_n)
        num_host = geometry.num_host_records(cfg)
        self.store = CkptStore(num_dev, num_host, rec, backup_window=int(CKPT_STORE_BACKUP_WINDOW.get()),
                               backup_bytes=int(CKPT_STORE_BACKUP_MIB.get()) << 20)
        self.cpu_pool: Any = None
        self.freed: dict[Any, None] = {}
        self._evicting = False
        self._cur_req: Any = None
        self._scan: dict[str, tuple[int, int, int]] = {}
        self._req_notes: dict[str, list[tuple[int, Any]]] = {}

        self.staged_by_req: dict[str, tuple[list[Any], Any, int]] = {}
        self.max_staged_blocks = max(len(self.mamba), self.pool.num_gpu_blocks // 32)
        self.fa_groups = [g for g in self.coord.attention_groups if issubclass(g.manager_cls, FullAttentionManager)]
        self.mamba_managers = [self.coord.single_type_managers[g] for g in self.mamba]
        self.counts = dict.fromkeys(("lookups", "staged", "staged_used", "staged_released", "no_room", "fa_short",
                                     "lost_this_step", "lost_incomplete", "flushed", "evict_saves"), 0)
        self._logged_at = time.monotonic()
        self._wrap_pool()
        self._wrap_manager(self.mamba_managers[0])
        self._wrap_kvm()
        logger.info("q36 GDN checkpoint store: %d device records (%.1f GiB carved from %d of %d KV blocks), %d host "
                    "records (%.1f GiB), %.1f MiB each; GDN groups %s", num_dev, num_dev * rec / (1 << 30),
                    full_n - int(cfg.num_blocks), full_n, num_host, num_host * rec / (1 << 30), rec / (1 << 20),
                    self.mamba)

    def _wrap_pool(self) -> None:
        pool, mset, freed = self.pool, self.mamba_set, self.freed
        orig_free, orig_evict = pool.free_blocks, pool._maybe_evict_cached_block
        orig_reset = pool.reset_prefix_cache

        def free_blocks(ordered_blocks: Any, evict_first: bool = False) -> None:
            blocks = ordered_blocks if isinstance(ordered_blocks, list) else list(ordered_blocks)
            orig_free(blocks, evict_first)
            for b in blocks:
                bh = b.block_hash
                if bh is not None and b.ref_cnt == 0 and not b.is_null and get_group_id(bh) in mset:
                    freed[get_block_hash(bh)] = None

        def evict(block: Any) -> bool:
            bh = block.block_hash
            if bh is not None and not self._evicting and get_group_id(bh) in mset:
                self._save_on_evict(get_block_hash(bh))
            return orig_evict(block)

        def reset_prefix_cache() -> bool:
            ok = orig_reset()
            if ok:
                self.store.reset()
                self._req_notes.clear()
                self.freed.clear()
                self._scan.clear()
            return ok

        pool.free_blocks = free_blocks
        pool._maybe_evict_cached_block = evict
        pool.reset_prefix_cache = reset_prefix_cache

    def _this_step(self, h: Any) -> bool:

        for gid, m in zip(self.mamba, self.mamba_managers):
            if make_block_hash_with_group_id(h, gid) in m.cached_blocks_this_step:
                return True
        return False

    def _state_blocks(self, h: Any) -> list[Any] | None:
        return self.pool.get_cached_block(h, self.mamba)

    def _save_on_evict(self, h: Any) -> None:
        self.freed.pop(h, None)
        if self.store.has_dev(h):
            return
        if self._this_step(h):
            self.counts["lost_this_step"] += 1
            return
        blocks = self._state_blocks(h)
        if blocks is None:
            self.counts["lost_incomplete"] += 1
            return
        self.counts["evict_saves"] += 1
        self.store.save(h, int(blocks[0].block_hash_num_tokens or 0), tuple(b.block_id for b in blocks))

    def _evict_free(self, b: Any) -> None:

        pool = self.pool
        if b.ref_cnt != 0 or b.block_hash is None:
            return
        self._evicting = True
        try:
            pool._maybe_evict_cached_block(b)
        finally:
            self._evicting = False
        q = pool.free_block_queue
        if b.prev_free_block is not None and b.next_free_block is not None:
            q.remove(b)
            q.prepend_n([b])

    def flush(self) -> None:

        for h in list(self.freed):
            blocks = self._state_blocks(h)
            if blocks is None:
                del self.freed[h]
                for gid in self.mamba:
                    b = self.pool.cached_block_hash_to_block.get_one_block(make_block_hash_with_group_id(h, gid))
                    if b is not None and b.ref_cnt == 0:
                        self._evict_free(b)
                self.counts["lost_incomplete"] += 1
                continue
            if any(b.ref_cnt > 0 for b in blocks):
                del self.freed[h]
                continue
            if self._this_step(h):
                continue
            del self.freed[h]
            self.store.save(h, int(blocks[0].block_hash_num_tokens or 0), tuple(b.block_id for b in blocks))
            for b in blocks:
                self._evict_free(b)
            self.counts["flushed"] += 1

    def _wrap_manager(self, m: Any) -> None:
        from vllm.v1.kv_cache_interface import get_reusable_prefix_length

        store, hbs = self.store, self.hbs
        lookahead = int(getattr(self.pool, "num_hash_lookahead_tokens", 0) or 0)
        orig_tip, orig_hit, orig_pop = m._record_tip, m.add_local_computed_blocks, m.pop_blocks_for_free

        def with_req(fn: Any) -> Any:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                req = kwargs.get("request", args[0] if args else None)
                prev = self._cur_req
                self._cur_req = req if hasattr(req, "num_prompt_tokens") else None
                try:
                    return fn(*args, **kwargs)
                finally:
                    self._cur_req = prev

            return wrapped

        def record_tip(request_id: str, block: Any) -> None:
            orig_tip(request_id, block)
            bh, depth = block.block_hash, block.block_hash_num_tokens
            if bh is None or depth is None:
                return
            h = get_block_hash(bh)
            req = self._cur_req
            kind = "plain"
            anc: list[Any] = []
            if req is not None and getattr(req, "request_id", None) == request_id:
                npt = int(req.num_prompt_tokens)
                if depth > npt:
                    kind = "decode"
                elif depth == get_reusable_prefix_length(npt, lookahead, hbs):
                    kind = "tail"
            notes = self._req_notes.setdefault(request_id, [])
            anc = [x for d, x in notes if d < depth]
            r = store.req_restore.get(request_id)
            if r is not None and r != h:
                anc.append(r)
                ck = store.map.get(r)
                if ck is not None:
                    anc.extend(a.hash for a in ck.anc)
            notes.append((depth, h))
            store.note(h, request_id, kind, anc)

        def add_local_computed_blocks(request_id: str, new_computed_blocks: Any, *args: Any, **kwargs: Any) -> None:
            orig_hit(request_id, new_computed_blocks, *args, **kwargs)
            if new_computed_blocks:
                last = new_computed_blocks[-1]
                if last.block_hash is not None and not last.is_null:
                    store.on_hit(request_id, get_block_hash(last.block_hash))

        def pop_blocks_for_free(request_id: str) -> Any:
            out = orig_pop(request_id)
            store.request_freed(request_id)
            self._scan.pop(request_id, None)
            self._req_notes.pop(request_id, None)
            return out

        m._record_tip = record_tip
        m.add_local_computed_blocks = add_local_computed_blocks
        m.pop_blocks_for_free = pop_blocks_for_free
        for name in ("cache_blocks", "cache_blocks_on_free", "prepare_prefill_checkpoint"):
            setattr(m, name, with_req(getattr(m, name)))

    def _wrap_kvm(self) -> None:
        kvm = self.kvm
        for name in ("get_computed_blocks", "get_computed_blocks_for_connector"):
            orig = getattr(kvm, name)

            def wrapped(request: Any, *args: Any, _orig: Any = orig, **kwargs: Any) -> Any:
                try:
                    self.stage(request)
                except Exception:
                    logger.exception("q36 GDN checkpoint store: staging failed for %s", request.request_id)
                return _orig(request, *args, **kwargs)

            setattr(kvm, name, wrapped)

    def _fa_reach(self, request: Any, max_length: int) -> int:
        view = UnionFAView(self.pool, self.cpu_pool)
        align = self.coord._cache_hit_alignment_tokens
        reach = max_length
        for g in self.fa_groups:
            _, hit = g.manager_cls.find_longest_cache_hit(
                block_hashes=request.block_hashes, max_length=reach, kv_cache_group_ids=list(g.group_ids),
                block_pool=view, block_size=g.block_size, manager_config=g.manager_config, alignment_tokens=align,
                dcp_world_size=1, num_request_tokens=request.num_tokens)
            reach = min(reach, hit)
            if reach <= 0:
                return 0
        return reach

    def _deepest(self, hashes: Any, hi: int) -> int:

        smap = self.store.map
        for i in range(hi - 1, -1, -1):
            ck = smap.get(hashes[i])
            if ck is not None and (ck.dev is not None or ck.host is not None):
                return i
        return -1

    def stage(self, request: Any) -> None:
        if not self.mamba or not getattr(request, "block_hashes", None):
            return
        if not self.kvm.prefix_cache_lookup_enabled(request):
            return
        hbs = self.hbs
        hashes = request.block_hashes
        max_len = request.get_max_cache_hit_length()
        n = min(len(hashes), max_len // hbs)
        if n <= 0:
            return
        key = (self.store.version, n)
        if self._scan.get(request.request_id) == key:
            return
        self.counts["lookups"] += 1
        i = self._deepest(hashes, n)
        if i < 0:
            self._scan[request.request_id] = key
            return
        reach = self._fa_reach(request, (i + 1) * hbs)
        if reach < (i + 1) * hbs:
            self.counts["fa_short"] += 1
            i = self._deepest(hashes, reach // hbs)
            if i < 0:
                self._scan[request.request_id] = key
                return
        h = hashes[i]
        if self._state_blocks(h) is not None:
            return
        old = self.staged_by_req.pop(request.request_id, None)
        if old is not None:
            self._release(old[0])
        pool = self.pool
        if pool.get_num_free_blocks() < len(self.mamba) + 1:
            self.counts["no_room"] += 1
            return
        blocks = pool.get_new_blocks(len(self.mamba))
        depth = (i + 1) * hbs
        for gid, b in zip(self.mamba, blocks):
            pool._insert_block_hash(make_block_hash_with_group_id(h, gid), b, num_tokens=depth)
        if not self.store.restore(h, tuple(b.block_id for b in blocks)):
            for b in blocks:
                pool._remove_cached_block_hashes(b)
            pool.free_blocks(blocks)
            return
        self.staged_by_req[request.request_id] = (blocks, h, STAGE_STEPS)
        self.counts["staged"] += 1

    def end_of_schedule(self) -> tuple[list[tuple], list[tuple]]:

        keep: dict[str, tuple[list[Any], Any, int]] = {}
        held = 0

        for rid, (blocks, h, left) in reversed(list(self.staged_by_req.items())):
            if blocks[0].ref_cnt > 1:
                self.counts["staged_used"] += 1
                self._release(blocks)
            elif left <= 1 or held + len(blocks) > self.max_staged_blocks:
                self.counts["staged_released"] += 1
                self._release(blocks)
            else:
                keep[rid] = (blocks, h, left - 1)
                held += len(blocks)
        self.staged_by_req = dict(reversed(list(keep.items())))
        self.flush()
        self.store.backup()
        self._maybe_log()
        return self.store.take_ops()

    def _release(self, blocks: list[Any]) -> None:
        self.pool.free_blocks(blocks)

    def staged_for(self, request_id: str) -> None:

        st = self.staged_by_req.pop(request_id, None)
        if st is not None:
            if st[0][0].ref_cnt > 1:
                self.counts["staged_used"] += 1
            else:
                self.counts["staged_released"] += 1
            self._release(st[0])

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        self._logged_at = now
        c = self.counts
        logger.info("q36 GDN checkpoint store: %s; staging: %s", self.store.stats_line(),
                    ", ".join(f"{k} {v}" for k, v in c.items() if v))

def attach_manager(kvm: Any) -> StoreHooks | None:

    global _HOOKS
    if not geometry.enabled() or not geometry.mamba_groups(kvm.kv_cache_config):
        return None
    if not kvm.enable_caching:
        logger.warning("VLLM_Q36_CKPT_STORE: prefix caching is off; store not installed")
        return None
    if geometry.host_bytes() <= 0:
        logger.warning("VLLM_Q36_CKPT_STORE: no host tier (VLLM_Q36_HOST_KV_GIB); the store runs without host records")
    _HOOKS = StoreHooks(kvm)
    _hook_load_path()
    return _HOOKS

def _hook_load_path() -> None:

    try:
        from vllm.q36.kv_capacity import load_path
    except ImportError:
        return
    cls = getattr(load_path, "LoadPath", None)
    if cls is None or getattr(cls.admit, "_q36_ckpt", False):
        return
    orig = cls.admit

    def admit(self: Any, request: Any, now: bool) -> str:
        hooks = _HOOKS
        if hooks is not None:
            try:
                hooks.stage(request)
            except Exception:
                logger.exception("q36 GDN checkpoint store: staging failed for %s", request.request_id)
        return orig(self, request, now)

    admit._q36_ckpt = True  # type: ignore[attr-defined]
    cls.admit = admit
    logger.info("q36 GDN checkpoint store: stages checkpoints before the load path's admission lookups")

def attach_connector(conn: Any) -> None:

    sm = getattr(conn, "scheduler_manager", None)
    if sm is not None:
        orig_build = conn.build_connector_meta

        def build_connector_meta(scheduler_output: Any) -> Any:
            hooks = _HOOKS
            pre: list[tuple] = []
            post: list[tuple] = []
            if hooks is not None:
                if hooks.cpu_pool is None:
                    hooks.cpu_pool = getattr(sm, "cpu_block_pool", None)
                pre, post = hooks.end_of_schedule()
            meta = orig_build(scheduler_output)
            meta.q36_ckpt_pre = pre
            meta.q36_ckpt_post = post
            return meta

        conn.build_connector_meta = build_connector_meta
    handler = getattr(conn, "worker_handler", None)
    if handler is not None:
        from vllm.q36.ckpt_store.worker import wrap_worker

        wrap_worker(handler)
