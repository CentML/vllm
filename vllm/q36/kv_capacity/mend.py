# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from typing import Any

from vllm.logger import init_logger
from vllm.q36.kv_capacity.diag import _UnionPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

logger = init_logger(__name__)

MEND_MIN_TOKENS = 8192
MEND_MAX_DEFERS = 16
MEND_MIN_WAIT_S = 1.0

class Mender:

    def __init__(self, sm: Any):
        self.sm = sm
        coord = sm.cpu_coordinator
        self.align = coord._cache_hit_alignment_tokens
        self.fa = None
        self.mamba: list[Any] = []
        for g in coord.attention_groups:
            manager_config, block_size, group_ids = g[0], g[1], list(g[2])
            if issubclass(g.manager_cls, FullAttentionManager) and self.fa is None:
                self.fa = (manager_config, block_size, group_ids)
            elif issubclass(g.manager_cls, MambaManager):
                self.mamba.append((manager_config, block_size, group_ids))

        self.pending: dict[int, None] = {}

        self.issued: set[int] = set()
        self.defers: dict[str, int] = {}
        self.first_defer: dict[str, float] = {}

        self.cpu_pins: dict[str, list[Any]] = {}
        self.counts = {"mends": 0, "defers": 0, "gave_up": 0, "blocks": 0}
        from vllm.q36.flags_kv_capacity import HOST_KV_DIVERGENT

        self.divergent = bool(HOST_KV_DIVERGENT)
        orig = sm.get_num_new_matched_tokens
        finished = sm.request_finished

        def request_finished(request: Any, block_ids: Any) -> Any:
            self._release(request.request_id)
            self._forget(request.request_id)
            return finished(request, block_ids)

        sm.request_finished = request_finished

        def get_num_new_matched_tokens(request: Any, num_computed_tokens: int) -> Any:
            out = orig(request, num_computed_tokens)
            if out[0] is None or getattr(request, "skip_reading_external_kv", False):
                return out
            try:
                return self.lookup(request, num_computed_tokens, out)
            except Exception:
                logger.exception("q36 host KV tier: mending failed; disabled")
                sm.get_num_new_matched_tokens = orig
                return out

        sm.get_num_new_matched_tokens = get_num_new_matched_tokens
        logger.info("q36 host KV tier: split prefixes mended (misses >= %d tokens that device + host hold together "
                    "are stored whole to the host, the request deferred up to %d steps and at least %.1f s)",
                    MEND_MIN_TOKENS, MEND_MAX_DEFERS, MEND_MIN_WAIT_S)

    def _fa_hit(self, pool: Any, hashes: Any, max_len: int, n_tokens: int) -> int:
        cfg, bs, gids = self.fa
        _, n = FullAttentionManager.find_longest_cache_hit(
            block_hashes=hashes, max_length=max_len, kv_cache_group_ids=gids, block_pool=pool, block_size=bs,
            manager_config=cfg, alignment_tokens=self.align, num_request_tokens=n_tokens)
        return n

    def _state_hit(self, pool: Any, hashes: Any, max_len: int, n_tokens: int) -> int:
        hit = max_len
        for cfg, bs, gids in self.mamba:
            _, n = MambaManager.find_longest_cache_hit(
                block_hashes=hashes, max_length=hit, kv_cache_group_ids=gids, block_pool=pool, block_size=bs,
                manager_config=cfg, alignment_tokens=self.align, num_request_tokens=n_tokens)
            hit = min(hit, n)
        return hit

    def _forget(self, req_id: str) -> None:
        self.defers.pop(req_id, None)
        self.first_defer.pop(req_id, None)

    def _release(self, req_id: str) -> None:
        pins = self.cpu_pins.pop(req_id, None)
        if pins:
            self.sm.cpu_block_pool.free_blocks(pins)

    def lookup(self, request: Any, num_computed_tokens: int, out: Any) -> Any:
        sm = self.sm
        gpu, cpu = sm._gpu_block_pool, sm.cpu_block_pool
        req_id = request.request_id
        n_tokens = request.num_tokens

        self._release(req_id)
        if self.divergent and not out[0] and self.mamba and num_computed_tokens:

            num_computed_tokens = self._state_hit(gpu, request.block_hashes, num_computed_tokens, n_tokens)
        got = num_computed_tokens + (out[0] or 0)
        if gpu is None or self.fa is None or n_tokens - got < MEND_MIN_TOKENS:
            self._forget(req_id)
            return out
        hashes = request.block_hashes
        max_len = n_tokens - 1
        union = _UnionPool(gpu, cpu)
        uni_fa = self._fa_hit(union, hashes, max_len, n_tokens)
        if uni_fa - got < MEND_MIN_TOKENS:
            self._forget(req_id)
            return out
        target = self._state_hit(union, hashes, uni_fa, n_tokens) if self.mamba else uni_fa
        if target - got < MEND_MIN_TOKENS:
            self._forget(req_id)
            return out
        n_defers = self.defers.get(req_id, 0)
        now = time.monotonic()
        if n_defers >= MEND_MAX_DEFERS and now - self.first_defer.get(req_id, now) >= MEND_MIN_WAIT_S:
            self.counts["gave_up"] += 1
            self._forget(req_id)
            return out

        hbs = gpu.hash_block_size
        fa_cfg, bs, fa_gids = self.fa
        assert bs % hbs == 0
        want: list[Any] = []
        for i in range(num_computed_tokens // bs, target // bs):
            h = hashes[(i + 1) * (bs // hbs) - 1]
            want.extend(make_block_hash_with_group_id(h, g) for g in fa_gids)
        h_state = hashes[target // hbs - 1]
        for _, _, gids in self.mamba:
            want.extend(make_block_hash_with_group_id(h_state, g) for g in gids)
        gpu_index, cpu_index = gpu.cached_block_hash_to_block, cpu.cached_block_hash_to_block
        pin: list[Any] = []
        host_pin: list[Any] = []
        for gh in want:
            if (cblk := cpu_index.get_one_block(gh)) is not None:
                host_pin.append(cblk)
                continue
            blk = gpu_index.get_one_block(gh)
            if blk is None:
                self._release(req_id)
                return out
            if blk.block_id in self.pending or blk.block_id in self.issued:
                continue
            pin.append(blk)
        if host_pin:
            cpu.touch(host_pin)
            self.cpu_pins[req_id] = host_pin
        if pin:

            gpu.touch(pin)
            for b in pin:
                self.pending[b.block_id] = None
            self.counts["blocks"] += len(pin)
        if n_defers == 0:
            self.counts["mends"] += 1
        self.counts["defers"] += 1
        if len(self.defers) > 100_000:
            self.defers.clear()
            self.first_defer.clear()
        self.defers[req_id] = n_defers + 1
        self.first_defer.setdefault(req_id, now)

        if (stale := getattr(sm, "_pending_cpu_hits", {}).pop(req_id, None)) is not None:
            sm._free_pending_cpu_hit(stale)
        return None, False

    def take_pending(self, limit: int) -> list[int]:

        if not self.pending or limit <= 0:
            return []
        ids = list(self.pending)[:limit]
        for i in ids:
            del self.pending[i]
            self.issued.add(i)
        return ids

    def stored(self, gpu_ids: Any) -> None:

        self.issued.difference_update(gpu_ids)
