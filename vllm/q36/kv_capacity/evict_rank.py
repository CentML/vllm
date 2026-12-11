# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import defaultdict
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id, make_block_hash_with_group_id

logger = init_logger(__name__)

COUNTS = ("demoted", "restored", "dead_nodes", "dead_dev_dropped", "dead_host_dropped", "uncovered_evicted", "c1_evicted",
          "c0_evicted", "superseded", "shadow_marks", "restores", "ignored_deprioritize", "adopted")

class Node:
    __slots__ = ("h", "u", "full", "parent", "children", "cover", "fa_dev", "fa_host", "st_dev", "st_host",
                 "counted", "has_fa", "hits", "restores", "superseded", "creator", "decode")

    def __init__(self, h: bytes, u: int, full: bool):
        self.h = h
        self.u = u
        self.full = full
        self.parent: Node | None = None
        self.children: set[Node] = set()
        self.cover = 0
        self.fa_dev: set[int] = set()
        self.fa_host: set[int] = set()
        self.st_dev: dict[int, set[int]] = {}
        self.st_host: dict[int, set[int]] = {}
        self.counted = False
        self.has_fa = False
        self.hits = 0
        self.restores = 0
        self.superseded = False
        self.creator: str | None = None
        self.decode = False

    def __repr__(self) -> str:
        return (f"Node(u={self.u}, full={self.full}, cover={self.cover}, fa={sorted(self.fa_dev)}/"
                f"{sorted(self.fa_host)}, st={ {g: sorted(s) for g, s in self.st_dev.items()} }/"
                f"{ {g: sorted(s) for g, s in self.st_host.items()} }, counted={self.counted})")

class CacheTree:

    def __init__(self, F: int, fa_groups: set[int], st_groups: set[int]):
        self.F = max(1, F)
        self.fa_groups = set(fa_groups)
        self.st_groups = set(st_groups)
        self.prefs: Any = None
        self.nodes: dict[bytes, Node] = {}
        self.on_reclass: Any = None
        self.on_dead: Any = None
        self.on_new: Any = None
        self.counts: dict[str, int] = defaultdict(int)
        self._dirty: list[Node] = []
        self._suspended = 0
        self.hbs = 128

        self.cause = "other"
        self.lost_states: dict[bytes, str] = {}

    def _parent_of(self, u: int, full: bool, hashes: Any) -> Node | None:
        if hashes is None or u <= 0:
            return None
        pu = u - self.F if full else (u // self.F) * self.F
        if pu <= 0 or pu > len(hashes):
            return None
        ph = bytes(hashes[pu - 1])
        p = self.nodes.get(ph)
        if p is None:

            p = Node(ph, pu, True)
            self.nodes[ph] = p
            self.counts["adopted"] += 1
            if self.on_new is not None:
                self.on_new(p)
                if p.fa_dev or p.fa_host:
                    self._settle(p)
        return p

    def node(self, h: bytes, u: int | None, hashes: Any = None) -> Node:
        n = self.nodes.get(h)
        if n is None:
            uu = -1 if u is None else u
            n = Node(h, uu, uu > 0 and uu % self.F == 0)
            self.nodes[h] = n
            if uu > 0:
                p = self._parent_of(uu, n.full, hashes)
                if p is not None:
                    n.parent = p
                    p.children.add(n)
            if self.on_new is not None:
                self.on_new(n)
        elif n.u < 0 and u is not None and u > 0:
            n.u = u
            n.full = u % self.F == 0
        if n.parent is None and hashes is not None and n.u > 0:
            p = self._parent_of(n.u, n.full, hashes)
            if p is not None and p is not n:
                n.parent = p
                p.children.add(n)
                if n.cover:
                    self._add_cover(p, n.cover)
        return n

    def insert(self, hg: bytes, bid: int, num_tokens: int | None, hbs: int, host: bool, req: Any = None) -> None:
        g = get_group_id(hg)
        if g not in self.fa_groups and g not in self.st_groups:
            return
        h = bytes(get_block_hash(hg))
        self.hbs = hbs
        u = None if not num_tokens else num_tokens // hbs
        hashes = getattr(req, "block_hashes", None) if req is not None else None
        n = self.node(h, u, hashes)
        if g in self.fa_groups:
            (n.fa_host if host else n.fa_dev).add(bid)
        else:
            (n.st_host if host else n.st_dev).setdefault(g, set()).add(bid)
            if not host and req is not None and n.creator is None:
                self._state_saved(n, req)
        self._settle(n)

    def remove(self, hg: bytes, bid: int, host: bool) -> None:
        g = get_group_id(hg)
        if g not in self.fa_groups and g not in self.st_groups:
            return
        n = self.nodes.get(bytes(get_block_hash(hg)))
        if n is None:
            return
        if g in self.fa_groups:
            (n.fa_host if host else n.fa_dev).discard(bid)
        else:
            s = (n.st_host if host else n.st_dev).get(g)
            if s is not None:
                s.discard(bid)
                if not s:
                    del (n.st_host if host else n.st_dev)[g]
        self._settle(n)

    def suspend(self) -> None:
        self._suspended += 1

    def resume(self) -> None:
        self._suspended -= 1
        if not self._suspended:
            dirty, self._dirty = self._dirty, []
            for n in dirty:
                if self.nodes.get(n.h) is n:
                    self._settle(n)

    def complete(self, n: Node) -> bool:
        return all((g in n.st_dev) or (g in n.st_host) for g in self.st_groups) if self.st_groups else False

    def _settle(self, n: Node) -> None:

        if self._suspended:
            self._dirty.append(n)
            return
        has_fa = bool(n.fa_dev or n.fa_host)
        counts = has_fa and self.complete(n)
        reclass: list[Node] = []
        if counts != n.counted:
            n.counted = counts
            if not counts:
                self._lost(n.h, self.cause if has_fa else "no_fa:" + self.cause)
            else:
                self.lost_states.pop(n.h, None)
            start = n if n.full else n.parent
            if start is not None:
                self._add_cover(start, 1 if counts else -1, reclass)
            reclass.append(n)
        if has_fa != n.has_fa:
            n.has_fa = has_fa
            reclass.append(n)
            if not has_fa and n.full:
                self._kill(n)
                return
        if not has_fa and not n.st_dev and not n.st_host and not n.children:
            self._forget(n)
        if reclass and self.on_reclass is not None:
            self.on_reclass(reclass)

    def _lost(self, h: bytes, cause: str) -> None:
        ls = self.lost_states
        ls[h] = cause
        if len(ls) > 262144:
            for k in list(ls)[:65536]:
                del ls[k]

    def _add_cover(self, start: Node, d: int, changed: list[Node] | None = None) -> None:
        x: Node | None = start
        while x is not None:
            old = x.cover
            x.cover = old + d
            if changed is not None and (old > 0) != (x.cover > 0):
                changed.append(x)
            x = x.parent

    def _forget(self, n: Node) -> None:
        if self.nodes.get(n.h) is n:
            del self.nodes[n.h]
        if n.parent is not None:
            n.parent.children.discard(n)
            n.parent = None

    def _kill(self, root: Node) -> None:

        reclass: list[Node] = []
        if root.parent is not None:
            if root.cover:
                self._add_cover(root.parent, -root.cover, reclass)
            root.parent.children.discard(root)
            root.parent = None
        dead: list[Node] = []
        stack = [root]
        while stack:
            x = stack.pop()
            dead.append(x)
            stack.extend(x.children)
            x.children = set()
            if self.nodes.get(x.h) is x:
                del self.nodes[x.h]
        self.counts["dead_nodes"] += len(dead)
        for x in dead:
            if x.counted:
                self._lost(x.h, "cut_off:" + self.cause)
        if reclass and self.on_reclass is not None:
            self.on_reclass(reclass)
        if self.on_dead is not None:
            self.on_dead(dead)

    def _state_saved(self, n: Node, req: Any) -> None:

        n.creator = getattr(req, "request_id", None)
        prompt = getattr(req, "num_prompt_tokens", None)
        n.decode = prompt is not None and n.u > 0 and n.u * self.hbs > prompt
        if not n.decode:
            n.hits += 1
        if self.prefs is not None:
            self.prefs.saved(n, req)

class RankPolicy:

    def __init__(self, sm: Any, window: Any = None, *, drop_dead: bool = False, prefer: bool = False):
        self.sm = sm
        self.window = window
        self.drop_dead = drop_dead
        self.prefer = prefer
        coord = sm.cpu_coordinator
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

        fa, st = set(), set()
        fa_bs = None
        for g in coord.attention_groups:
            if issubclass(g.manager_cls, FullAttentionManager):
                fa.update(g.group_ids)
                fa_bs = fa_bs or g.block_size
            elif issubclass(g.manager_cls, MambaManager):
                st.update(g.group_ids)
        self.hbs = int(sm.hash_block_size)
        F = max(1, (fa_bs or self.hbs) // self.hbs)
        self.tree = CacheTree(F, fa, st)
        self.prefs: Any = None
        if prefer:
            from vllm.q36.kv_capacity.ckpt_prefer import CkptPrefer

            self.prefs = self.tree.prefs = CkptPrefer(self.tree)
        self.tree.on_reclass = self._reclass
        self.tree.on_dead = self._dead
        self.tree.on_new = self._adopt
        self.fa_groups, self.st_groups = fa, st
        self.c0: set[int] = set()
        self.dead_dev: set[int] = set()
        self.dead_host: set[int] = set()

        self.host_c0: dict[int, None] | None = None
        self.gpu: Any = None
        self.cpu = sm.cpu_block_pool
        self.counts = self.tree.counts
        self._last = dict(self.counts)
        self._req: Any = None
        self.backup: Any = None
        self._wrap_cpu(self.cpu)
        bind = sm.bind_gpu_block_pool

        def bind_gpu_block_pool(pool: Any) -> None:
            bind(pool)
            self._wrap_gpu(pool)

        sm.bind_gpu_block_pool = bind_gpu_block_pool
        if getattr(sm, "_gpu_block_pool", None) is not None:
            self._wrap_gpu(sm._gpu_block_pool)
        logger.info("q36 cache tree (VLLM_Q36_HOST_EVICT_RANK): %d hash units per full-attention block, groups FA %s / "
                    "GDN %s; dead subtrees dropped from both tiers: %s; checkpoint preferences: %s", F, sorted(fa),
                    sorted(st), drop_dead, prefer)

    def dev_class(self, b: Any) -> int:

        if b.block_id in self.dead_dev:
            return 0
        hg = b.block_hash
        if hg is None:
            return 0
        g = get_group_id(hg)
        nodes = self.tree.nodes
        if g in self.fa_groups:
            keys = [hg]
            sec = self.gpu.cached_block_hashes_by_block.get(b.block_id) if self.gpu is not None else None
            if sec:
                keys.extend(sec)
            for k in keys:
                n = nodes.get(bytes(get_block_hash(k)))
                if n is None:
                    return 1
                if n.full and n.cover > 0:
                    return 1
                if not n.full and n.counted:
                    return 1
            return 0
        if g in self.st_groups:
            n = nodes.get(bytes(get_block_hash(hg)))
            if n is None:
                return 1
            if not n.counted:
                return 0

            return 1
        return 1

    def backup_ok(self, b: Any) -> bool:

        if self.prefs is None:
            return True
        hg = b.block_hash
        if hg is None or get_group_id(hg) not in self.st_groups:
            return True
        n = self.tree.nodes.get(bytes(get_block_hash(hg)))
        return n is None or not self.prefs.preferred(n)

    def _c0_reason(self, b: Any) -> str:
        if b.block_id in self.dead_dev:
            return "dead"
        hg = b.block_hash
        if hg is None:
            return "none"
        g = get_group_id(hg)
        n = self.tree.nodes.get(bytes(get_block_hash(hg)))
        if n is None:
            return "unknown"
        if g in self.fa_groups:
            return "uncovered"
        if not n.counted:
            return "incomplete" if n.has_fa else "no_fa"
        if self.prefs is not None and n.superseded:
            return "superseded"
        return "shadowed" if self.prefs is not None else "c0"

    def is_c0_drop(self, b: Any) -> bool:
        return b.block_id in self.c0 or b.block_id in self.dead_dev

    def is_sync_copied(self, b: Any) -> bool:
        return self.backup is not None and b.block_id in self.backup.sync_now

    def _demote(self, b: Any) -> None:
        if b.ref_cnt != 0 or b.prev_free_block is None or b.block_hash is None or b.block_id in self.c0:
            return
        q = self.gpu.free_block_queue
        q.remove(b)
        q.insert_before_cached([b])
        self.c0.add(b.block_id)
        self.counts["demoted"] += 1

    def _dev_blocks(self, n: Node, fa: bool = True, st: bool = True) -> list[Any]:
        if self.gpu is None:
            return []
        blocks = self.gpu.blocks
        out = [blocks[i] for i in n.fa_dev] if fa else []
        if st:
            for s in n.st_dev.values():
                out.extend(blocks[i] for i in s)
        return out

    @staticmethod
    def _cached_ids(pool: Any, key: Any) -> list[int]:
        idx = pool.cached_block_hash_to_block
        dup = idx._dup_ids.get(key)
        if dup is not None:
            return list(dup)
        bid = idx._cache.get(key)
        return [] if bid is None else [bid]

    def _adopt(self, n: Node) -> None:

        for g in self.fa_groups | self.st_groups:
            key = make_block_hash_with_group_id(n.h, g)
            for pool, host in ((self.gpu, False), (self.cpu, True)):
                if pool is None:
                    continue
                for bid in self._cached_ids(pool, key):
                    (self.dead_host if host else self.dead_dev).discard(bid)
                    if g in self.fa_groups:
                        (n.fa_host if host else n.fa_dev).add(bid)
                    else:
                        (n.st_host if host else n.st_dev).setdefault(g, set()).add(bid)

    def _restore(self, b: Any) -> None:

        q = self.gpu.free_block_queue
        q.remove(b)
        q.append(b)
        self.c0.discard(b.block_id)
        self.counts["restored"] += 1
        if self.backup is not None:
            self.backup.on_dev_free(b, False)

    def host_class(self, hb: Any) -> int:

        if hb.block_id in self.dead_host:
            return 0
        hg = hb.block_hash
        if hg is None:
            return 0
        n = self.tree.nodes.get(bytes(get_block_hash(hg)))
        if n is None:
            return 1
        if get_group_id(hg) in self.fa_groups:
            keys = [hg, *self.cpu.cached_block_hashes_by_block.get(hb.block_id, ())]
            for k in keys:
                m = self.tree.nodes.get(bytes(get_block_hash(k)))
                if m is None or (m.full and m.cover > 0) or (not m.full and m.counted):
                    return 1
            return 0
        return 1 if n.counted else 0

    def _host_mark(self, n: Node) -> None:
        hc = self.host_c0
        if hc is None:
            return
        blocks = self.cpu.blocks
        for i in [*n.fa_host, *(x for v in n.st_host.values() for x in v)]:
            if self.host_class(blocks[i]) == 0:
                hc[i] = None
            else:
                hc.pop(i, None)

    def pop_host_c0(self, ok: Any) -> Any:

        hc = self.host_c0
        if not hc:
            return None
        blocks = self.cpu.blocks
        for i in list(hc)[:256]:
            hb = blocks[i]
            if hb.block_hash is None or self.host_class(hb) != 0:
                del hc[i]
                continue
            if hb.ref_cnt == 0 and hb.prev_free_block is not None and ok(hb):
                del hc[i]
                return hb
        return None

    def _reclass(self, nodes: list[Node]) -> None:
        if self.host_c0 is not None:
            for n in nodes:
                self._host_mark(n)
        if self.gpu is None:
            return
        for n in nodes:
            for b in self._dev_blocks(n):
                if b.ref_cnt != 0 or b.prev_free_block is None:
                    continue
                cls = self.dev_class(b)
                if cls == 0:
                    self._demote(b)
                elif b.block_id in self.c0:
                    self._restore(b)

    def _dead(self, nodes: list[Node]) -> None:
        gpu, cpu = self.gpu, self.cpu
        for n in nodes:
            if gpu is not None:
                for b in self._dev_blocks(n):
                    if self.drop_dead and b.ref_cnt == 0 and b.prev_free_block is not None and not b.is_null:
                        q = gpu.free_block_queue
                        q.remove(b)
                        self.c0.discard(b.block_id)
                        self.dead_dev.add(b.block_id)
                        self._orig_evict(b)
                        self.dead_dev.discard(b.block_id)
                        q.prepend_n([b])
                        self.counts["dead_dev_dropped"] += 1
                    else:
                        self.dead_dev.add(b.block_id)
                        if b.ref_cnt == 0 and b.prev_free_block is not None:
                            self._demote(b)
            hbs = [i for i in n.fa_host] + [i for s in n.st_host.values() for i in s]
            for i in hbs:
                hb = cpu.blocks[i]
                if self.drop_dead and hb.ref_cnt == 0 and hb.prev_free_block is not None and hb.block_hash is not None:
                    cq = cpu.free_block_queue
                    cq.remove(hb)
                    self._orig_cpu_evict(hb)
                    cq.prepend_n([hb])
                    self.counts["dead_host_dropped"] += 1
                elif hb.block_hash is not None:
                    self.dead_host.add(i)
                    if self.host_c0 is not None:
                        self.host_c0[i] = None

    def _wrap_cpu(self, pool: Any) -> None:
        if getattr(pool, "_q36_tree", None) is self:
            return
        pool._q36_tree = self
        tree = self.tree
        insert, remove = pool._insert_block_hash, pool._remove_cached_block_hashes
        self._orig_cpu_evict = pool._maybe_evict_cached_block

        def _insert_block_hash(hg: Any, block: Any, num_tokens: Any) -> None:
            had = block.block_hash == hg or pool.cached_block_hash_to_block.contain(hg, block.block_id)
            insert(hg, block, num_tokens)
            if not had:
                tree.insert(hg, block.block_id, num_tokens, self.hbs, host=True)

        def _remove_cached_block_hashes(block: Any) -> Any:
            removed = remove(block)
            self.dead_host.discard(block.block_id)
            for hg in removed:
                tree.remove(hg, block.block_id, host=True)
            return removed

        reset = pool.reset_prefix_cache

        def reset_prefix_cache() -> bool:
            ok = reset()
            if ok:
                self.reset()
            return ok

        pool.reset_prefix_cache = reset_prefix_cache
        pool._insert_block_hash = _insert_block_hash
        pool._remove_cached_block_hashes = _remove_cached_block_hashes

    def _wrap_gpu(self, pool: Any) -> None:
        if getattr(pool, "_q36_tree", None) is self:
            return
        pool._q36_tree = self
        self.gpu = pool
        tree = self.tree
        insert, remove = pool._insert_block_hash, pool._remove_cached_block_hashes
        cache_full, cache_partial, move = pool.cache_full_blocks, pool.cache_partial_block, pool.move_block_hashes
        free_blocks, touch, get_new_blocks = pool.free_blocks, pool.touch, pool.get_new_blocks
        deprioritize, evict = pool.deprioritize_blocks, pool._maybe_evict_cached_block
        self._orig_evict = evict
        c0, dead_dev = self.c0, self.dead_dev

        def _insert_block_hash(hg: Any, block: Any, num_tokens: Any) -> None:
            had = block.block_hash == hg or pool.cached_block_hash_to_block.contain(hg, block.block_id)
            insert(hg, block, num_tokens)
            if not had:
                tree.insert(hg, block.block_id, num_tokens, self.hbs, host=False, req=self._req)

        def _remove_cached_block_hashes(block: Any) -> Any:
            removed = remove(block)
            dead_dev.discard(block.block_id)
            for hg in removed:
                tree.remove(hg, block.block_id, host=False)
            return removed

        def cache_full_blocks(request: Any, *args: Any, **kwargs: Any) -> Any:
            prev, self._req = self._req, request
            try:
                return cache_full(request, *args, **kwargs)
            finally:
                self._req = prev

        def cache_partial_block(request: Any, *args: Any, **kwargs: Any) -> Any:
            prev, self._req = self._req, request
            try:
                return cache_partial(request, *args, **kwargs)
            finally:
                self._req = prev

        def move_block_hashes(src: Any, dst: Any) -> Any:
            tree.suspend()
            try:
                return move(src, dst)
            finally:
                tree.resume()

        def free_blocks_ranked(ordered_blocks: Any, evict_first: bool = False) -> None:
            blocks = list(ordered_blocks)
            for b in blocks:
                c0.discard(b.block_id)
            free_blocks(blocks, evict_first=evict_first)
            bk = self.backup
            for b in blocks:
                if b.ref_cnt or b.block_hash is None or b.prev_free_block is None or b.is_null:
                    continue
                if self.dev_class(b) == 0:
                    self._demote(b)
                elif bk is not None:
                    bk.on_dev_free(b, evict_first)

        def touch_ranked(blocks: Any) -> None:
            blocks = list(blocks) if not isinstance(blocks, (list, tuple)) else blocks
            for b in blocks:
                c0.discard(b.block_id)
            touch(blocks)

        def get_new_blocks_ranked(num_blocks: int) -> Any:
            ret = get_new_blocks(num_blocks)
            for b in ret:
                c0.discard(b.block_id)
            return ret

        def evict_ranked(block: Any) -> bool:
            if block.block_hash is not None:
                cls = self.dev_class(block)
                self.counts["c1_evicted" if cls else "c0_evicted"] += 1
                tree.cause = ("dev_c1" if self.backup_ok(block) else "dev_c1:preferred") if cls \
                    else "dev_c0:" + self._c0_reason(block)
                bk = self.backup
                if bk is not None and cls and block.ref_cnt == 0:

                    bk.on_dev_evict(block)
            try:
                return evict(block)
            finally:
                tree.cause = "other"
                c0.discard(block.block_id)
                if self.backup is not None:
                    self.backup.sync_now.discard(block.block_id)

        def deprioritize_ranked(blocks: Any) -> None:
            if self.prefs is not None:
                self.counts["ignored_deprioritize"] += 1
                return
            deprioritize(blocks)

        reset = pool.reset_prefix_cache

        def reset_prefix_cache() -> bool:
            ok = reset()
            if ok:
                self.reset()
            return ok

        pool.reset_prefix_cache = reset_prefix_cache
        pool._insert_block_hash = _insert_block_hash
        pool._remove_cached_block_hashes = _remove_cached_block_hashes
        pool.cache_full_blocks = cache_full_blocks
        pool.cache_partial_block = cache_partial_block
        pool.move_block_hashes = move_block_hashes
        pool.free_blocks = free_blocks_ranked
        pool.touch = touch_ranked
        pool.get_new_blocks = get_new_blocks_ranked
        pool._maybe_evict_cached_block = evict_ranked
        pool.deprioritize_blocks = deprioritize_ranked

        idx = pool.cached_block_hash_to_block
        for hg, bid in list(getattr(idx, "_cache", {}).items()):
            b = pool.blocks[bid]
            tree.insert(hg, bid, b.block_hash_num_tokens if b.block_hash == hg else None, self.hbs, host=False)

    def reset(self) -> None:

        t = self.tree
        t.nodes.clear()
        self.c0.clear()
        self.dead_dev.clear()
        self.dead_host.clear()
        for pool, host in ((self.gpu, False), (self.cpu, True)):
            if pool is None:
                continue
            idx = pool.cached_block_hash_to_block
            for hg in list(idx._cache):
                for bid in self._cached_ids(pool, hg):
                    b = pool.blocks[bid]
                    t.insert(hg, bid, b.block_hash_num_tokens if b.block_hash == hg else None, self.hbs, host=host)
        logger.info("q36 cache tree: prefix cache reset, %d nodes rebuilt from the pools", len(t.nodes))

    def audit(self) -> list[str]:

        bad: list[str] = []
        t = self.tree
        seen: dict[tuple[bytes, int, bool], set[int]] = {}
        inflight: set[int] = set()
        if self.backup is not None:
            inflight = {c for _, c, _, _ in self.backup.pending_sync}
            for recs in self.backup.sync_by_event.values():
                inflight.update(c for _, c, _, _ in recs)
        for host, pool in ((False, self.gpu), (True, self.cpu)):
            if pool is None:
                continue
            for b in pool.blocks:
                if b.block_hash is None or b.is_null:
                    continue
                keys = [b.block_hash, *pool.cached_block_hashes_by_block.get(b.block_id, ())]
                for hg in keys:
                    g = get_group_id(hg)
                    if g not in self.fa_groups and g not in self.st_groups:
                        continue
                    if not pool.cached_block_hash_to_block.contain(hg, b.block_id):
                        continue
                    seen.setdefault((bytes(get_block_hash(hg)), g, host), set()).add(b.block_id)
        for (h, g, host), bids in seen.items():
            n = t.nodes.get(h)
            if n is None:
                dead = self.dead_host if host else self.dead_dev
                if not all(i in dead for i in bids):
                    bad.append(f"entry {h[:6].hex()} g{g} {'host' if host else 'dev'} {sorted(bids)} not in the tree")
                continue
            have = (n.fa_host if host else n.fa_dev) if g in self.fa_groups else \
                (n.st_host if host else n.st_dev).get(g, set())
            if not bids <= have:
                bad.append(f"node {h[:6].hex()} g{g}: pool {sorted(bids)} tree {sorted(have)}")
        by_node: dict[tuple[bytes, bool], set[int]] = {}
        for (hh, _, hs), v in seen.items():
            by_node.setdefault((hh, hs), set()).update(v)
        for h, n in t.nodes.items():
            for host, sets in ((False, [n.fa_dev, *n.st_dev.values()]), (True, [n.fa_host, *n.st_host.values()])):
                have = by_node.get((h, host), set())
                for sset in sets:
                    for i in sset:
                        if i not in have and not (host and i in inflight):
                            bad.append(f"node {h[:6].hex()}: block {i} ({'host' if host else 'dev'}) not cached")
            if n.parent is not None and n not in n.parent.children:
                bad.append(f"node {h[:6].hex()}: parent does not list it")
            for c in n.children:
                if c.parent is not n:
                    bad.append(f"node {h[:6].hex()}: child with another parent")
            if n.full:
                want = int(n.counted) + sum(c.cover if c.full else int(c.counted) for c in n.children)
                if want != n.cover:
                    bad.append(f"node {h[:6].hex()} u{n.u}: cover {n.cover} != {want}")
            want_c = bool(n.fa_dev or n.fa_host) and t.complete(n)
            if want_c != n.counted:
                bad.append(f"node {h[:6].hex()}: counted {n.counted} != {want_c}")
        return bad

    def log_line(self) -> str:
        d = {k: self.counts.get(k, 0) - self._last.get(k, 0) for k in COUNTS}
        self._last = dict(self.counts)
        t = self.tree
        st_nodes = sum(1 for n in t.nodes.values() if n.counted)
        return (f"; tree {len(t.nodes)} nodes ({st_nodes} counting GDN states), evicted {d['c0_evicted']} class 0 / "
                f"{d['c1_evicted']} class 1, demoted {d['demoted']} (restored {d['restored']}), {d['dead_nodes']} nodes cut off ({d['dead_dev_dropped']} "
                f"device / {d['dead_host_dropped']} host blocks dropped), {len(self.c0)} in the class-0 region"
                + (f", {d['superseded']} states superseded, {d['restores']} restores, {d['ignored_deprioritize']} "
                   f"nightly deprioritizations ignored" if self.prefs is not None else ""))

def install(sm: Any, window: Any) -> RankPolicy | None:
    from vllm.q36.flags_attention_kv import DIE_LOCAL_KV
    from vllm.q36.flags_host_tier3 import CKPT_PREFER, DIE_EVICT, HOST_EVICT_RANK

    if not HOST_EVICT_RANK:
        return None
    pol = RankPolicy(sm, window, drop_dead=bool(DIE_EVICT), prefer=bool(CKPT_PREFER))
    if DIE_EVICT and not DIE_LOCAL_KV:
        logger.info("q36 VLLM_Q36_DIE_EVICT without die-local KV: dead subtrees dropped, no per-die allocation")
    return pol
