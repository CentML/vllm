# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

logger = init_logger(__name__)

MISS_TOKENS = 8192
LOG_INTERVAL_S = 30.0
SAMPLES = 3
CLASSES = ("split", "no_state", "evicted", "unseen")

class _UnionPool:

    def __init__(self, a: Any, b: Any):
        self.a, self.b = a, b
        self.hash_block_size = a.hash_block_size
        self.null_block = a.null_block

    def get_cached_block(self, block_hash: Any, group_ids: list[int]) -> Any:
        return self.a.get_cached_block(block_hash, group_ids) or self.b.get_cached_block(block_hash, group_ids)

class _SeenPool:

    def __init__(self, ref: Any, seen: set, first_counted: int):
        self.hash_block_size = ref.hash_block_size
        self.null_block = ref.null_block
        self.seen = seen
        self.first_counted = first_counted
        self.idx = 0
        self.old = 0
        self.new = 0

    def get_cached_block(self, block_hash: Any, group_ids: list[int]) -> Any:
        if self.idx >= self.first_counted:
            if block_hash in self.seen:
                self.old += 1
            else:
                self.new += 1
        self.seen.add(block_hash)
        self.idx += 1
        return [self.null_block] * len(group_ids)

class MissDiag:

    def __init__(self, sm: Any, window: Any = None):
        self.sm = sm
        self.window = window
        self.samples_left = SAMPLES
        coord = sm.cpu_coordinator
        self.align = coord._cache_hit_alignment_tokens
        self.fa = None
        self.mamba: list[Any] = []
        for g in coord.attention_groups:
            manager_config, block_size, group_ids = g[0], g[1], g[2]
            if issubclass(g.manager_cls, FullAttentionManager) and self.fa is None:
                self.fa = (manager_config, block_size, list(group_ids))
            elif issubclass(g.manager_cls, MambaManager):
                self.mamba.append((manager_config, block_size, list(group_ids)))
        self.seen: set = set()
        self.why: dict[str, int] = {}
        from vllm.q36.flags_kv_capacity import HOST_KV_DIAG_MIN, HOST_KV_DIVERGENT

        global MISS_TOKENS
        MISS_TOKENS = max(1, int(HOST_KV_DIAG_MIN.get() or MISS_TOKENS))

        self.divergent = bool(HOST_KV_DIVERGENT)
        self.c = {"lookups": 0, "tokens": 0, "dev": 0, "host": 0, "misses": 0, **{k: 0 for k in CLASSES},
                  "n_split": 0, "split_dev_fa": 0, "split_host_state": 0}
        self._last = dict(self.c)
        self._logged_at = time.monotonic()
        orig = sm.get_num_new_matched_tokens

        def get_num_new_matched_tokens(request: Any, num_computed_tokens: int) -> Any:
            out = orig(request, num_computed_tokens)
            if out[0] is None:
                return out
            try:
                self.observe(request, num_computed_tokens, out[0] or 0)
            except Exception:
                logger.exception("q36 host KV tier diagnostic failed; disabled")
                sm.get_num_new_matched_tokens = orig
            return out

        sm.get_num_new_matched_tokens = get_num_new_matched_tokens
        logger.info("q36 host KV tier diagnostic on: misses >= %d tokens classified (split / no_state / evicted / "
                    "unseen), logged every %.0f s", MISS_TOKENS, LOG_INTERVAL_S)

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

    def observe(self, request: Any, num_computed_tokens: int, ext: int) -> None:
        sm = self.sm
        gpu = sm._gpu_block_pool
        if gpu is None or self.fa is None:
            return
        hashes = request.block_hashes
        n_tokens = request.num_tokens
        max_len = n_tokens - 1
        if self.divergent and not ext and self.mamba and num_computed_tokens:

            num_computed_tokens = self._state_hit(gpu, hashes, num_computed_tokens, n_tokens)
        got = num_computed_tokens + ext
        c = self.c
        c["lookups"] += 1
        c["tokens"] += n_tokens
        c["dev"] += num_computed_tokens
        c["host"] += ext
        seen = _SeenPool(gpu, self.seen, got // self.fa[1])
        self._fa_hit(seen, hashes, max_len, n_tokens)
        miss = n_tokens - got
        if miss >= MISS_TOKENS:
            c["misses"] += 1
            union = _UnionPool(gpu, sm.cpu_block_pool)
            uni_fa = self._fa_hit(union, hashes, max_len, n_tokens)
            uni_state = self._state_hit(union, hashes, uni_fa, n_tokens) if self.mamba else uni_fa
            if uni_state - got >= MISS_TOKENS:
                cls = "split"

                c["n_split"] += 1
                if self._fa_hit(gpu, hashes, max_len, n_tokens) > num_computed_tokens:
                    c["split_dev_fa"] += 1
                if self.mamba and self._state_hit(sm.cpu_block_pool, hashes, uni_state, n_tokens) == uni_state:
                    c["split_host_state"] += 1
                if self.samples_left > 0:
                    self.samples_left -= 1
                    self._sample(request, num_computed_tokens, ext, uni_fa, uni_state)
            elif uni_fa - got >= MISS_TOKENS:
                cls = "no_state"
                self._why_no_state(hashes, got, uni_fa)
            elif seen.old >= seen.new:
                cls = "evicted"
            else:
                cls = "unseen"
            c[cls] += miss
        self._maybe_log()

    def _sample(self, request: Any, dev_hit: int, ext: int, uni_fa: int, uni_state: int) -> None:

        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        sm = self.sm
        gpu, cpu = sm._gpu_block_pool, sm.cpu_block_pool
        hashes, n = request.block_hashes, request.num_tokens
        hbs = gpu.hash_block_size
        dev_fa = self._fa_hit(gpu, hashes, n - 1, n)
        cpu_from = self._fa_hit(cpu, hashes[dev_fa // hbs:], n - 1 - dev_fa, n - dev_fa) if dev_fa < n - 1 else 0
        cpu_from_hit = self._fa_hit(cpu, hashes[dev_hit // hbs:], n - 1 - dev_hit, n - dev_hit)
        dev_states = []
        for _, _, gids in self.mamba:
            for g in gids:
                where = []
                for pos in (uni_state, dev_fa):
                    i = pos // hbs - 1
                    if i < 0 or i >= len(hashes):
                        where.append("-")
                        continue
                    gh = make_block_hash_with_group_id(hashes[i], g)
                    b = gpu.cached_block_hash_to_block.get_one_block(gh)
                    on_host = cpu.cached_block_hash_to_block.get_one_block(gh) is not None
                    stale = self.window is not None and b is not None and b.block_id in self.window.stale
                    where.append(f"{'d' if b is not None else ''}{b.ref_cnt if b is not None else ''}"
                                 f"{'s' if stale else ''}{'h' if on_host else ''}" or "none")
                dev_states.append("/".join(where))
        dev_deepest = self._state_hit(gpu, hashes, n - 1, n) if self.mamba else 0
        logger.info(
            "q36 host KV tier diagnostic, split case: %d prompt tokens, device hit %d (+ host %d), device "
            "full-attention reach %d, deepest device state %d, host full attention from the device reach %d / from "
            "the hit %d, union reach %d with a state at %d; state at the union point / at the device reach per GDN "
            "group (d<ref>: device, s: superseded, h: host): %s",
            n, dev_hit, ext, dev_fa, dev_deepest, cpu_from, cpu_from_hit, uni_fa, uni_state, " ".join(dev_states))

    def _why_no_state(self, hashes: Any, got: int, reach: int) -> None:

        pol = getattr(self.window, "policy", None) if self.window is not None else None
        if pol is None:
            return
        lost = pol.tree.lost_states
        hbs = pol.hbs
        why = "none_recorded"
        for u in range(min(reach // hbs, len(hashes)), got // hbs, -1):
            c = lost.get(bytes(hashes[u - 1]))
            if c is not None:
                why = c
                break
        self.why[why] = self.why.get(why, 0) + 1

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        d = {k: v - self._last[k] for k, v in self.c.items()}
        if d["lookups"]:
            tok = max(d["tokens"], 1)
            logger.info(
                "q36 host KV tier diagnostic, last %.0f s: %d lookups, %.1f M prompt tokens: device hit %.4f, host "
                "hit %.4f, %d misses >= %d tokens: missed %.4f (split %.4f, no_state %.4f, evicted %.4f, unseen "
                "%.4f; split cases %d: device full-attention hit past the hit %d, state on the host %d); %d "
                "distinct blocks seen",
                now - self._logged_at, d["lookups"], d["tokens"] / 1e6, d["dev"] / tok, d["host"] / tok,
                d["misses"], MISS_TOKENS, sum(d[k] for k in CLASSES) / tok, d["split"] / tok, d["no_state"] / tok,
                d["evicted"] / tok, d["unseen"] / tok, d["n_split"], d["split_dev_fa"], d["split_host_state"],
                len(self.seen),
            )
            if self.why:
                logger.info("q36 host KV tier diagnostic: no_state misses by where the state went: %s",
                            ", ".join(f"{k} {v}" for k, v in sorted(self.why.items(), key=lambda kv: -kv[1])))
                self.why = {}
        self._last = dict(self.c)
        self._logged_at = now
        self.samples_left = SAMPLES
