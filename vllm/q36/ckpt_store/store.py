# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

OP_SAVE, OP_RESTORE_D, OP_RESTORE_H, OP_D2H = 0, 1, 2, 3
OP_NAMES = ("save", "restore_d", "restore_h", "d2h")

COUNTS = (
    "saved", "save_no_room", "save_skipped_dropped", "save_have", "restored_dev", "restored_host",
    "evict_dev_host_kept", "evict_to_host", "evict_dropped_c0", "evict_dropped_c1", "host_replaced",
    "host_dev_released", "backups", "superseded", "superseded_pending", "decode_dropped", "decode_dropped_pending",
    "dropped", "hits", "miss_lookups",
)

class Ck:

    __slots__ = ("hash", "depth", "dev", "host", "hits", "restores", "superseded", "tick", "decode", "creator",
                 "anc", "below", "cls")

    def __init__(self, h: Any, depth: int, creator: str | None, decode: bool):
        self.hash = h
        self.depth = depth
        self.dev: int | None = None
        self.host: int | None = None
        self.hits = 0
        self.restores = 0
        self.superseded = False
        self.tick = 0
        self.decode = decode
        self.creator = creator
        self.anc: list[Ck] = []
        self.below = 0
        self.cls = -1

class Pending:

    __slots__ = ("creator", "decode", "superseded", "dropped", "anc_hashes")

    def __init__(self, creator: str | None, decode: bool, anc_hashes: list[Any]):
        self.creator = creator
        self.decode = decode
        self.superseded = False
        self.dropped = False
        self.anc_hashes = anc_hashes

class CkptStore:
    def __init__(self, num_dev: int, num_host: int, rec_bytes: int, *, backup_window: int = 64,
                 backup_bytes: int = 256 << 20, max_pending: int = 1 << 16, max_created: int = 1 << 17):
        self.num_dev = int(num_dev)
        self.num_host = int(num_host)
        self.rec_bytes = max(1, int(rec_bytes))
        self.backup_window = int(backup_window)
        self.backup_bytes = int(backup_bytes)
        self.free_dev: list[int] = list(range(self.num_dev - 1, -1, -1))
        self.free_host: list[int] = list(range(self.num_host - 1, -1, -1))
        self.map: dict[Any, Ck] = {}

        self.dev_lru: list[OrderedDict[Any, Ck]] = [OrderedDict(), OrderedDict()]
        self.host_lru: OrderedDict[Any, Ck] = OrderedDict()
        self.tick = 0
        self.pre: list[tuple] = []
        self.post: list[tuple] = []
        self.pending: OrderedDict[Any, Pending] = OrderedDict()
        self.max_pending = max_pending
        self.created: OrderedDict[str, list[Any]] = OrderedDict()
        self.max_created = max_created
        self.req_restore: dict[str, Any] = {}

        self.waiting_anc: dict[Any, list[Ck]] = {}
        self.req_decode: dict[str, Any] = {}
        self.victims = 0
        self.victim_rate = 0.0
        self.version = 0
        self.counts = dict.fromkeys(COUNTS, 0)

    def _next_tick(self) -> int:
        self.tick += 1
        return self.tick

    @staticmethod
    def _class(ck: Ck) -> int:
        return 0 if ck.superseded or (ck.below > 0 and ck.hits == 0) else 1

    def _refile(self, ck: Ck, touch: bool = False) -> None:

        h = ck.hash
        if ck.cls >= 0:
            self.dev_lru[ck.cls].pop(h, None)
            ck.cls = -1
        if ck.dev is not None:
            c = self._class(ck)
            self.dev_lru[c][h] = ck
            ck.cls = c
        if ck.host is not None:
            if touch or h not in self.host_lru:
                self.host_lru.pop(h, None)
                self.host_lru[h] = ck
        else:
            self.host_lru.pop(h, None)

    def _release_dev(self, ck: Ck) -> None:
        if ck.dev is not None:
            self.free_dev.append(ck.dev)
            ck.dev = None
        self._refile(ck)

    def _release_host(self, ck: Ck) -> None:
        if ck.host is not None:
            self.free_host.append(ck.host)
            ck.host = None
        self._refile(ck)

    def _drop(self, ck: Ck) -> None:

        if self.map.get(ck.hash) is not ck:
            return
        del self.map[ck.hash]
        if ck.dev is not None:
            self.free_dev.append(ck.dev)
            ck.dev = None
        if ck.host is not None:
            self.free_host.append(ck.host)
            ck.host = None
        self._refile(ck)
        for a in ck.anc:
            if self.map.get(a.hash) is a:
                a.below -= 1
                if a.below == 0 and a.dev is not None:
                    self._refile(a)
        self.counts["dropped"] += 1

    def _alloc_dev(self) -> int | None:
        while True:
            if self.free_dev:
                return self.free_dev.pop()
            if not self._evict_dev():
                return None

    def _evict_dev(self) -> bool:
        lru = self.dev_lru[0] if self.dev_lru[0] else self.dev_lru[1]
        if not lru:
            return False
        h, ck = next(iter(lru.items()))
        cls = ck.cls
        if cls == 1:
            self.victims += 1
        if ck.host is not None:
            self._release_dev(ck)
            self.counts["evict_dev_host_kept"] += 1
            return True
        if cls == 1:
            hr = self._alloc_host(ck.tick, backup=False)
            if hr is not None:
                self.pre.append((OP_D2H, ck.dev, hr))
                ck.host = hr
                self.counts["evict_to_host"] += 1
                self._release_dev(ck)
                return True
            self.counts["evict_dropped_c1"] += 1
        else:
            self.counts["evict_dropped_c0"] += 1
        self._drop(ck)
        return True

    def _alloc_host(self, older_than: int, backup: bool) -> int | None:
        while True:
            if self.free_host:
                return self.free_host.pop()
            if not self.host_lru:
                return None
            h, ck = next(iter(self.host_lru.items()))
            if ck.tick >= older_than or (backup and ck.dev is not None):
                return None
            self.counts["host_replaced"] += 1
            if ck.dev is not None:
                self._release_host(ck)
                self.counts["host_dev_released"] += 1
            else:
                self._drop(ck)

    def note(self, h: Any, req_id: str | None, kind: str, anc_hashes: list[Any]) -> None:

        p = self.pending.get(h)
        if p is None:
            p = Pending(req_id, kind == "decode", anc_hashes)
            self.pending[h] = p
            while len(self.pending) > self.max_pending:
                self.pending.popitem(last=False)
        if req_id is not None:
            lst = self.created.get(req_id)
            if lst is None:
                lst = self.created[req_id] = []
                while len(self.created) > self.max_created:
                    self.created.popitem(last=False)
            lst.append(h)
        if kind == "tail" and req_id is not None:
            r = self.req_restore.get(req_id)
            if r is not None and r != h:
                self.supersede(r, 1)
        if kind == "decode" and req_id is not None:
            prev = self.req_decode.get(req_id)
            if prev is not None and prev != h:
                self._drop_decode_unshared(prev)
            self.req_decode[req_id] = h

    def _drop_decode_unshared(self, h: Any) -> None:
        ck = self.map.get(h)
        if ck is not None:
            if ck.decode and ck.hits == 0:
                self._drop(ck)
                self.counts["decode_dropped"] += 1
            return
        p = self.pending.get(h)
        if p is not None and p.decode:
            p.dropped = True
            self.counts["decode_dropped_pending"] += 1

    def supersede(self, h: Any, max_restores: int) -> None:
        ck = self.map.get(h)
        if ck is not None:
            if ck.restores <= max_restores and not ck.superseded:
                ck.superseded = True
                self.counts["superseded"] += 1
                if ck.dev is not None:
                    self._refile(ck)
            return
        p = self.pending.get(h)
        if p is not None and not p.superseded:
            p.superseded = True
            self.counts["superseded_pending"] += 1

    def on_hit(self, req_id: str, h: Any) -> None:

        self.req_restore[req_id] = h
        ck = self.map.get(h)
        if ck is None:
            p = self.pending.get(h)
            if p is not None:
                p.superseded = False
            return
        self.counts["hits"] += 1
        ck.hits += 1
        ck.restores += 1
        ck.superseded = False
        ck.tick = self._next_tick()
        self._refile(ck, touch=True)
        creator = ck.creator
        if creator is not None and creator != req_id:
            for x in self.created.pop(creator, ()):
                if x == h:
                    continue
                c = self.map.get(x)
                if c is not None:
                    if c.creator == creator:
                        self.supersede(x, 0)
                else:
                    p = self.pending.get(x)
                    if p is not None and p.creator == creator and not p.superseded:
                        p.superseded = True
                        self.counts["superseded_pending"] += 1

    def request_freed(self, req_id: str) -> None:
        self.req_restore.pop(req_id, None)
        self.req_decode.pop(req_id, None)

    def has_dev(self, h: Any) -> bool:
        ck = self.map.get(h)
        return ck is not None and ck.dev is not None

    def save(self, h: Any, depth: int, block_ids: tuple[int, ...]) -> bool:

        p = self.pending.pop(h, None)
        ck = self.map.get(h)
        if ck is not None and ck.dev is not None:
            self.counts["save_have"] += 1
            return True
        if p is not None and p.dropped:
            self.counts["save_skipped_dropped"] += 1
            return False
        r = self._alloc_dev()
        if r is None:
            self.counts["save_no_room"] += 1
            return False
        self.pre.append((OP_SAVE, tuple(block_ids), r))
        if ck is None:
            ck = Ck(h, depth, p.creator if p is not None else None, p.decode if p is not None else False)
            if p is not None:
                ck.superseded = p.superseded
                anc = []
                for x in p.anc_hashes:
                    a = self.map.get(x)
                    if a is not None:
                        anc.append(a)
                    else:
                        lst = self.waiting_anc.get(x)
                        if lst is None:
                            if len(self.waiting_anc) >= self.max_pending:
                                self.waiting_anc.pop(next(iter(self.waiting_anc)))
                            lst = self.waiting_anc[x] = []
                        lst.append(ck)
                ck.anc = anc
                for a in anc:
                    a.below += 1
                    if a.below == 1 and a.dev is not None:
                        self._refile(a)
            for d in self.waiting_anc.pop(h, ()):
                if self.map.get(d.hash) is d:
                    d.anc.append(ck)
                    ck.below += 1
            self.map[h] = ck
            self.version += 1
        ck.dev = r
        ck.tick = self._next_tick()
        self._refile(ck, touch=True)
        self.counts["saved"] += 1
        return True

    def restore(self, h: Any, block_ids: tuple[int, ...]) -> bool:

        ck = self.map.get(h)
        if ck is None:
            return False
        if ck.dev is not None:
            self.pre.append((OP_RESTORE_D, ck.dev, tuple(block_ids)))
            self.counts["restored_dev"] += 1
        elif ck.host is not None:
            self.pre.append((OP_RESTORE_H, ck.host, tuple(block_ids)))
            self.counts["restored_host"] += 1
        else:
            return False
        ck.tick = self._next_tick()
        self._refile(ck, touch=True)
        return True

    def lookup(self, h: Any) -> Ck | None:
        ck = self.map.get(h)
        if ck is None or (ck.dev is None and ck.host is None):
            return None
        return ck

    def backup(self) -> None:

        self.victim_rate = 0.75 * self.victim_rate + 0.25 * self.victims
        self.victims = 0
        if self.num_host <= 0 or self.backup_window <= 0:
            return
        budget = max(self.backup_bytes, math.ceil(2.0 * self.victim_rate) * self.rec_bytes)
        n_max = budget // self.rec_bytes
        if n_max <= 0:
            return
        cands = []
        for i, ck in enumerate(self.dev_lru[1].values()):
            if i >= self.backup_window:
                break
            if ck.host is None:
                cands.append(ck)
        n = 0
        for ck in cands:
            if n >= n_max:
                break
            if ck.dev is None or ck.host is not None or self.map.get(ck.hash) is not ck:
                continue
            hr = self._alloc_host(ck.tick, backup=True)
            if hr is None:
                continue
            if ck.dev is None or self.map.get(ck.hash) is not ck:
                self.free_host.append(hr)
                continue
            self.post.append((OP_D2H, ck.dev, hr))
            ck.host = hr
            self._refile(ck)
            self.counts["backups"] += 1
            n += 1

    def take_ops(self) -> tuple[list[tuple], list[tuple]]:
        pre, post = self.pre, self.post
        self.pre, self.post = [], []
        return pre, post

    def reset(self) -> None:
        for ck in list(self.map.values()):
            self._drop(ck)
        self.pending.clear()
        self.waiting_anc.clear()
        self.created.clear()
        self.req_restore.clear()
        self.req_decode.clear()

    def used_dev(self) -> int:
        return self.num_dev - len(self.free_dev)

    def used_host(self) -> int:
        return self.num_host - len(self.free_host)

    def audit(self) -> list[str]:
        bad = []
        devs = [ck.dev for ck in self.map.values() if ck.dev is not None]
        hosts = [ck.host for ck in self.map.values() if ck.host is not None]
        if len(set(devs)) != len(devs):
            bad.append("device record owned twice")
        if len(set(hosts)) != len(hosts):
            bad.append("host record owned twice")
        if set(devs) & set(self.free_dev):
            bad.append("device record both owned and free")
        if set(hosts) & set(self.free_host):
            bad.append("host record both owned and free")
        if len(devs) + len(self.free_dev) != self.num_dev:
            bad.append(f"device records {len(devs)} + free {len(self.free_dev)} != {self.num_dev}")
        if len(hosts) + len(self.free_host) != self.num_host:
            bad.append(f"host records {len(hosts)} + free {len(self.free_host)} != {self.num_host}")
        filed = {h for lru in self.dev_lru for h in lru}
        if filed != {ck.hash for ck in self.map.values() if ck.dev is not None}:
            bad.append("device eviction sets differ from device records")
        if set(self.host_lru) != {ck.hash for ck in self.map.values() if ck.host is not None}:
            bad.append("host eviction set differs from host records")
        for ck in self.map.values():
            if ck.dev is not None and ck.cls != self._class(ck):
                bad.append(f"checkpoint filed under class {ck.cls}, is {self._class(ck)}")
                break
        return bad

    def stats_line(self) -> str:
        c = self.counts
        return (f"device {self.used_dev()}/{self.num_dev} (class 0: {len(self.dev_lru[0])}), host "
                f"{self.used_host()}/{self.num_host}, pending {len(self.pending)}; " +
                ", ".join(f"{k} {v}" for k, v in c.items() if v))
