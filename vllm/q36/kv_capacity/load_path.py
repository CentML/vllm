# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger
from vllm.q36.kv_capacity.promote import TierUnionPool, die_stripe, hybrid_hit
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

logger = init_logger(__name__)

GO, DEFER, WAIT = "go", "defer", "wait"
STALE_STEPS = 256
MAX_PIN_FRACTION = 0.25
MAX_ERRORS = 8
LOG_INTERVAL_S = 30.0
COUNTS = ("lookups", "promotions", "blocks", "fa_blocks", "reused", "holes", "state_only", "gain_tokens", "defers",
          "no_room", "stale", "abandoned", "nightly", "short", "covered", "errors",
          "now", "next_step", "shared", "waits", "checked")

class PendingUnionPool(TierUnionPool):

    def __init__(self, gpu: Any, cpu: Any, pending: dict):
        super().__init__(gpu, cpu)
        self._p = pending

    def get_cached_block(self, block_hash: Any, kv_cache_group_ids: list[int]) -> list[Any] | None:
        out = []
        for gid in kv_cache_group_ids:
            key = make_block_hash_with_group_id(block_hash, gid)
            blk = self._g.get_one_block(key)
            if blk is None:
                blk = self._p.get(key)
                if blk is None:
                    blk = self._c.get_one_block(key)
                    if blk is None:
                        return None
            out.append(blk)
        return out

@dataclass
class Load:
    req_id: str
    pins: list[Any]
    new: list[Any]
    cpu_blocks: list[Any]
    keys: list[list[tuple[Any, int | None]]]
    now: bool
    step: int
    need: int = 0
    registered: bool = False

class LoadPath:
    def __init__(self, sched: Any, sm: Any, window: Any, stripe: Any = 0):
        from vllm.q36.flags_load_path import LOAD_PATH_ACCOUNTING, LOAD_PATH_NOW, LOAD_PATH_WATERMARK_TOKENS

        self.sched = sched
        self.sm = sm
        self.window = window
        self.stripe = stripe
        self.coord = sm.cpu_coordinator
        self.fa_groups = {gid for g in self.coord.attention_groups
                          if issubclass(g.manager_cls, FullAttentionManager) for gid in g.group_ids}
        self.now_mode = LOAD_PATH_NOW.get()
        self.accounting = bool(LOAD_PATH_ACCOUNTING)
        managers = sched.kv_cache_manager.coordinator.single_type_managers
        wm_tokens = int(LOAD_PATH_WATERMARK_TOKENS.get())
        self.watermark = sum(cdiv(wm_tokens, m.block_size) for m in managers if not isinstance(m, MambaManager))
        self.managers = managers
        self.by_req: dict[str, Load] = {}
        self.pending: dict[Any, Any] = {}
        self.pending_ids: set[int] = set()
        self.pre: list[Load] = []
        self.post: list[Load] = []
        self.step = 0
        self.counts = dict.fromkeys(COUNTS, 0)
        self.recent: deque[tuple] = deque(maxlen=64)
        self._resv: int | None = None
        self._pass_admitted: list[Any] = []
        self._logged_at = time.monotonic()
        self._last = dict(self.counts)
        self._wrap()
        logger.info("q36 load path: union lookups at admission, loads of the blocks the device lacks only, q36 "
                    "accounting %s (watermark %d blocks), pre-ops %s, one batched copy per step and phase%s",
                    "for every admission" if self.accounting else "for admissions with loads", self.watermark,
                    {"q36": "when the step has no other work", "always": "always", "never": "never"}[self.now_mode],
                    f", die-striped full-attention blocks ({int(stripe)} per run)" if stripe else "")

    def _wrap(self) -> None:
        sm = self.sm
        after_alloc, build, finished, reset = (sm.update_state_after_alloc, sm.build_connector_meta,
                                               sm.request_finished, sm.reset)

        def get_num_new_matched_tokens(request: Any, num_computed_tokens: int) -> Any:
            return 0, False

        def update_state_after_alloc(request: Any, blocks: Any, num_external_tokens: int) -> Any:
            ld = self.by_req.get(request.request_id)
            if ld is not None and ld.registered:
                self._release(ld)
            self._pass_admitted.append(request)
            return after_alloc(request, blocks, num_external_tokens)

        def build_connector_meta(scheduler_output: Any) -> Any:
            meta = build(scheduler_output)
            try:
                self._end_pass(meta)
            except Exception:
                self.counts["errors"] += 1
                logger.exception("q36 load path: end of pass failed")
                raise
            return meta

        def request_finished(request: Any, block_ids: Any) -> Any:
            ld = self.by_req.get(request.request_id)
            if ld is not None:
                if ld.registered:
                    self._release(ld)
                    self.counts["abandoned"] += 1
                else:
                    ld.req_id = ""
            return finished(request, block_ids)

        def reset_() -> Any:
            for ld in [ld for ld in self.by_req.values() if ld.registered]:
                self._release(ld)
            return reset()

        sm.get_num_new_matched_tokens = get_num_new_matched_tokens
        sm.update_state_after_alloc = update_state_after_alloc
        sm.build_connector_meta = build_connector_meta
        sm.request_finished = request_finished
        sm.reset = reset_

    def admit(self, request: Any, now: bool) -> str:

        if getattr(request, "skip_reading_external_kv", False) or not request.block_hashes:
            return GO
        if request.request_id in self.by_req:
            return GO
        try:
            return self._admit(request, now)
        except Exception:
            self.counts["errors"] += 1
            if self.counts["errors"] >= MAX_ERRORS:
                logger.exception("q36 load path: admission failed (%d times); host hits off from here",
                                 self.counts["errors"])
                self.sched._q36_load_path = None
            else:
                logger.exception("q36 load path: admission failed; this request takes the device hit alone")
            return GO

    def _reservation(self, req_id: str) -> int:

        if self._resv is None:
            fn = getattr(self.sched, "_inflight_prefill_reserved_blocks", None)
            self._resv = int(fn()) if fn is not None else 0
            self._pass_admitted = []
        extra = 0
        fn = getattr(self.sched, "_request_remaining_blocks", None)
        if fn is not None:
            for r in self._pass_admitted:
                if r.num_computed_tokens < r.num_tokens and not r.is_finished():
                    extra += int(fn(r))
        extra += sum(ld.need for rid, ld in self.by_req.items() if rid != req_id)
        return self._resv + extra

    def _prompt_need(self, request: Any, hit: int) -> int:

        sched = self.sched
        total = min(request.num_tokens, sched.max_model_len)
        spec = getattr(sched, "num_spec_tokens", 0) or 0
        if spec:
            total += 1 + spec + (getattr(sched, "num_lookahead_tokens", 0) or 0)
        need = 0
        for m in self.managers:
            if isinstance(m, MambaManager):
                need += 1 + int(getattr(m, "num_speculative_blocks", 0) or 0)
            else:
                need += max(0, cdiv(total, m.block_size) - hit // m.block_size)
        return need

    def _admit(self, request: Any, now: bool) -> str:
        sm = self.sm
        gpu, cpu = sm._gpu_block_pool, sm.cpu_block_pool
        if gpu is None:
            return GO
        n_tokens = request.num_tokens
        max_len = n_tokens - 1
        hashes = request.block_hashes
        self.counts["lookups"] += 1
        uni_blocks, uni = hybrid_hit(self.coord, PendingUnionPool(gpu, cpu, self.pending), hashes, max_len, n_tokens)
        gpu_self = gpu._weak_self
        pins: list[Any] = []
        promote: list[tuple[int, int, Any]] = []
        shared = False
        holes = False
        seen: set[int] = set()
        for gid, blocks in enumerate(uni_blocks):
            seen_host = False
            for pos, blk in enumerate(blocks):
                if blk.is_null:
                    continue
                if blk.pool is gpu_self:
                    if blk.block_id in seen:
                        continue
                    seen.add(blk.block_id)
                    pins.append(blk)
                    if blk.block_id in self.pending_ids:
                        shared = True
                    if seen_host and gid in self.fa_groups:
                        holes = True
                else:
                    promote.append((gid, pos, blk))
                    seen_host = True

        in_queue = sum(1 for b in pins if b.ref_cnt == 0)
        avail = gpu.get_num_free_blocks() - in_queue
        if promote or self.accounting:
            self.counts["checked"] += 1
            prompt_need = self._prompt_need(request, uni)
            need = len(promote) + prompt_need + self.watermark
            busy = (bool(self.sched.running) or bool(getattr(self.sched, "_inflight_prefills", ()))
                    or bool(self.by_req))
            resv = self._reservation(request.request_id) if busy else 0
            capped = bool(promote) and (self.pinned_blocks() + len(pins) + len(promote)
                                        > max(256, gpu.num_gpu_blocks * MAX_PIN_FRACTION))
            if busy and (avail - resv < need or capped):
                self.counts["waits"] += 1
                if promote:
                    self.counts["no_room"] += 1
                self.recent.append((request.request_id, uni, len(promote), len(pins), avail, resv, need, "wait"))
                return WAIT
        if not promote and not shared:
            return GO

        now = (self.now_mode == "always" or (self.now_mode == "q36" and now)) and not shared
        _, dev = hybrid_hit(self.coord, gpu, hashes, max_len, n_tokens)

        gpu.touch(pins)
        cpu.touch([b for _, _, b in promote])
        new: list[Any] = []
        try:
            self._allocate(gpu, promote, new)
        except Exception:
            gpu.free_blocks(new)
            gpu.free_blocks(reversed(pins))
            cpu.free_blocks([b for _, _, b in promote])
            raise
        keys = []
        by_block = cpu.cached_block_hashes_by_block
        for _, _, hb in promote:
            k = [(hb.block_hash, hb.block_hash_num_tokens)]
            k.extend((h, None) for h in by_block.get(hb.block_id, ()))
            keys.append(k)
        ld = Load(req_id=request.request_id, pins=pins + new, new=new, cpu_blocks=[b for _, _, b in promote],
                  keys=keys, now=now, step=self.step, need=0 if now else self._prompt_need(request, uni))
        self.by_req[request.request_id] = ld
        c = self.counts
        if promote:
            c["promotions"] += 1
            c["blocks"] += len(new)
            c["fa_blocks"] += sum(1 for gid, _, _ in promote if gid in self.fa_groups)
            c["state_only"] += int(all(gid not in self.fa_groups for gid, _, _ in promote))
            c["holes"] += int(holes)
            c["gain_tokens"] += max(0, uni - dev)
            c["reused"] += len(pins)
        c["shared"] += int(shared)
        if now:
            self._register(ld)
            self.pre.append(ld)
            c["now"] += 1
            self.recent.append((request.request_id, uni, len(promote), len(pins), dev, "now"))
            return GO
        for blk, k in zip(new, keys):
            self.pending_ids.add(blk.block_id)
            for key, _ in k:
                self.pending.setdefault(key, blk)
        self.post.append(ld)
        c["next_step"] += 1
        c["defers"] += 1
        self.recent.append((request.request_id, uni, len(promote), len(pins), dev, "next step"))
        return DEFER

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

    def _register(self, ld: Load) -> None:
        gpu = self.sm._gpu_block_pool
        for blk, keys in zip(ld.new, ld.keys):
            for n, (key, num_tokens) in enumerate(keys):
                gpu._insert_block_hash(key, blk, num_tokens=num_tokens if n == 0 else None)
        ld.registered = True

    def _end_pass(self, meta: Any) -> None:
        self.step += 1
        self._resv = None
        self._pass_admitted = []
        cpu = self.sm.cpu_block_pool
        for ld in self.post:
            self._register(ld)
        self.pending.clear()
        self.pending_ids.clear()
        if self.pre:
            meta.q36_load_pre_cpu = [b.block_id for ld in self.pre for b in ld.cpu_blocks]
            meta.q36_load_pre_gpu = [b.block_id for ld in self.pre for b in ld.new]
        if self.post:
            meta.q36_load_post_cpu = [b.block_id for ld in self.post for b in ld.cpu_blocks]
            meta.q36_load_post_gpu = [b.block_id for ld in self.post for b in ld.new]

        for ld in self.pre + self.post:
            if ld.cpu_blocks:
                cpu.free_blocks(reversed(ld.cpu_blocks))
                ld.cpu_blocks = []
            if not ld.req_id:
                self._release(ld)
                self.counts["abandoned"] += 1
        self.pre = []
        self.post = []
        if self.step % 64 == 0:
            self._expire()
        self._maybe_log()

    def _release(self, ld: Load) -> None:
        for k in [k for k, v in self.by_req.items() if v is ld]:
            del self.by_req[k]
        if ld.pins:

            self.sm._gpu_block_pool.free_blocks(reversed(ld.pins))
            ld.pins = []

    def _expire(self) -> None:
        for ld in [ld for ld in self.by_req.values() if ld.registered and self.step - ld.step > STALE_STEPS]:
            self.counts["stale"] += 1
            self._release(ld)

    def pinned_blocks(self) -> int:
        return sum(len(ld.pins) for ld in self.by_req.values())

    def residency(self) -> str:
        from vllm.q36.kv_capacity.promote import Promoter

        return Promoter.residency(self)  # type: ignore[arg-type]

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        d = {k: v - self._last[k] for k, v in self.counts.items()}
        if d["lookups"] or d["promotions"]:
            logger.info("q36 load path, last %.0f s: %d admissions looked up, %d with loads (%d in the admitting "
                        "step, %d in the next, %d sharing a load), %d blocks loaded (%d full-attention, %d state-only "
                        "admissions), %d device blocks reused, %d hit tokens gained; %d admissions waited on q36's "
                        "accounting (%d of them with loads); %d blocks pinned now",
                        now - self._logged_at, d["lookups"], d["promotions"], d["now"], d["next_step"], d["shared"],
                        d["blocks"], d["fa_blocks"], d["state_only"], d["reused"], d["gain_tokens"], d["waits"],
                        d["no_room"], self.pinned_blocks())
        self._last = dict(self.counts)
        self._logged_at = now

def install(sched: Any) -> LoadPath | None:

    from vllm.q36.flags_load_path import LOAD_PATH

    if not LOAD_PATH:
        return None
    conn = getattr(sched, "connector", None)
    sm = getattr(conn, "scheduler_manager", None)
    win = getattr(conn, "q36_window", None)
    if sm is None or win is None or getattr(sm, "_gpu_block_pool", None) is None:
        logger.warning("VLLM_Q36_LOAD_PATH ignored: needs the 'simple-lazy' host KV tier (VLLM_Q36_HOST_KV_GIB > 0, "
                       "Q36HostTierConnector)")
        return None
    lp = LoadPath(sched, sm, win, die_stripe(getattr(sched, "kv_cache_config", None)))
    if win.promoter is not None or win.mender is not None:
        logger.info("q36 load path: supersedes %s (their lookups are not called)",
                    "promotion" if win.promoter is not None else "mending")
    win.promoter = lp
    if getattr(conn, "q36_prefetch", False):
        conn.q36_prefetch = False
    return lp
