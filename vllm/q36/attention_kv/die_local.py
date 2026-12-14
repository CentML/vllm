# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

_logged = False
_stats = {True: 0, False: 0}
GRANULE = 2 << 20
SCAN = 64

MIN_RUN_BYTES = 32 << 20

MAX_EXACT_RUN_BLOCKS = 64

@dataclass(frozen=True)
class FracStripe:

    block_bytes: int
    run_bytes: int

    def die(self, block_id: int) -> int:
        return ((block_id * self.block_bytes + self.block_bytes // 2) // self.run_bytes) % 2

    def __int__(self) -> int:
        return round(self.run_bytes / self.block_bytes)

def stripe_blocks(block_bytes: int, granule: int = GRANULE) -> int | FracStripe:

    base = math.lcm(block_bytes, granule) // block_bytes
    exact = base * max(1, -(-MIN_RUN_BYTES // (base * block_bytes)))
    if exact <= MAX_EXACT_RUN_BLOCKS:
        return exact
    return FracStripe(block_bytes, -(-MIN_RUN_BYTES // granule) * granule)

def run_bytes(stripe: int | FracStripe, block_bytes: int) -> int:
    return stripe.run_bytes if isinstance(stripe, FracStripe) else stripe * block_bytes

def block_die(block_id: int, stripe: int | FracStripe) -> int:
    if isinstance(stripe, FracStripe):
        return stripe.die(block_id)
    return (block_id // stripe) % 2

@dataclass
class State:
    sm_die: torch.Tensor | None = None
    stripe_pages: int = 1
    stripe_blocks: Any = 0

_state = State()

def state() -> State:
    return _state

def domain_fn(segment_offsets: list[int], segment_strides: list[int], granule: int):

    offs = list(segment_offsets)
    R = [run_bytes(stripe_blocks(s, granule), s) for s in segment_strides]

    def domain_of(offset: int) -> int:
        i = max(0, bisect.bisect_right(offs, offset) - 1)
        mid = offset - offset % granule + granule // 2
        return (max(0, mid - offs[i]) // R[i]) % 2

    return domain_of

def setup_memory(kv_cache: Any, block_size_tokens: int) -> bool:

    from vllm.q36.attention_kv import ops

    dev = kv_cache.buffer.device
    if ops.locality_domains(dev) != 2:
        logger.warning("q36 die-local KV: device has one locality domain; KV stays interleaved")
        return False
    granule = ops.localized_granularity(dev)
    strides = list(kv_cache.segment_strides)
    runs = {stripe_blocks(s, granule) for s in strides}
    if len(runs) != 1:
        logger.warning("q36 die-local KV: segments with different block strides %s; KV stays interleaved", set(strides))
        return False
    S = runs.pop()
    if stripe_blocks(strides[0], GRANULE) != S:
        logger.warning("q36 die-local KV: driver granule %d != %d assumed by the scheduler", granule, GRANULE)
    vbuf = kv_cache.buffer._buffer
    if vbuf.committed_bytes > 0:

        logger.info("q36 die-local KV: %d bytes committed before placement stay interleaved", vbuf.committed_bytes)
    vbuf.q36_domain_of = domain_fn(list(kv_cache.segment_offsets), strides, granule)
    vbuf.q36_device = dev.index
    die = ops.probe_dies(dev.index)
    if die is None:
        return False
    sm_die, counts, ratio = die
    if block_size_tokens % 128:
        logger.warning("q36 die-local KV: block size %d not a multiple of 128 tokens", block_size_tokens)
        return False
    _state.sm_die = sm_die
    _state.stripe_pages = block_size_tokens // 128
    _state.stripe_blocks = S
    logger.info(
        "q36 die-local KV: blocks in runs of %s per die (block %d B, granule %d B); SMs per die %s, far/near %.2f; "
        "decode_dl stripe %d pages",
        S if isinstance(S, int) else f"~{int(S)} ({S.run_bytes} B runs)", strides[0], granule, counts, ratio,
        _state.stripe_pages,
    )
    return True

def map_chunk_localized(vbuf: Any, offset: int, size: int) -> None:

    from vllm.q36.attention_kv import ops

    g = vbuf.granularity
    dom = vbuf.q36_domain_of
    pieces: list[tuple[int, int, int]] = []
    for o in range(offset, offset + size, g):
        d = dom(o)
        if pieces and pieces[-1][2] == d:
            pieces[-1] = (pieces[-1][0], pieces[-1][1] + g, d)
        else:
            pieces.append((o, g, d))
    driver = vbuf._driver
    driver.ensure_context(vbuf.device_index)
    for o, n, d in pieces:

        try:
            handle = driver.create(n, vbuf.device_index, 0, locality_domain=d)
        except RuntimeError:

            torch.accelerator.empty_cache()
            handle = driver.create(n, vbuf.device_index, 0, locality_domain=d)
        try:
            driver.map(vbuf.base_ptr + o, n, handle)
        except RuntimeError:
            driver.release(handle)
            raise
        vbuf._handles.append((handle, o, n))
    del ops

def get_new_blocks_striped(block_pool: Any, num_blocks: int, first_index: int, stripe: int) -> list:

    global _logged, _scan
    if not _logged:
        _logged = True
        _scan = _scan_entries()
        logger.info("q36 die-local KV (scheduler): striped allocation, %s blocks per die run, window %d", stripe, _scan)
    q = block_pool.free_block_queue
    if num_blocks <= 0:
        return block_pool.get_new_blocks(0)
    if num_blocks > block_pool.get_num_free_blocks():
        raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
    picked = []

    window: list[Any] = []
    node = q.fake_free_list_head.next_free_block
    tail = q.fake_free_list_tail
    for i in range(num_blocks):
        while len(window) < SCAN and node is not None and node is not tail:
            window.append(node)
            node = node.next_free_block
        want = (first_index + i) % 2
        k = -1
        for j, cand in enumerate(window):
            if block_die(cand.block_id, stripe) == want:
                k = j
                break
        if k < 0 and _scan > SCAN:

            limit = _scan + i
            while len(window) < limit and node is not None and node is not tail:
                cand = node
                window.append(cand)
                node = node.next_free_block
                if block_die(cand.block_id, stripe) == want:
                    k = len(window) - 1
                    break
        picked.append(window.pop(max(k, 0)))
    n0 = _stats[True] + _stats[False]
    for i, b in enumerate(picked):
        _stats[block_die(b.block_id, stripe) == (first_index + i) % 2] += 1
    n = _stats[True] + _stats[False]
    if n >= 1024 and n.bit_length() > n0.bit_length():
        logger.info("q36 die-local KV (scheduler): %d of %d blocks on their stripe die", _stats[True], n)

    for b in reversed(picked):
        q.remove(b)
        q.prepend(b) if hasattr(q, "prepend") else _prepend(q, b)
    return block_pool.get_new_blocks(num_blocks)

_scan = SCAN

def _scan_entries() -> int:

    try:
        from vllm.q36.flags_host_tier3 import DIE_EVICT, DIE_EVICT_SCAN, HOST_EVICT_RANK

        if DIE_EVICT and HOST_EVICT_RANK:
            return max(SCAN, int(DIE_EVICT_SCAN.get()))
    except Exception:  # pragma: no cover - flags module missing
        pass
    return SCAN

def _prepend(q: Any, block: Any) -> None:

    head = q.fake_free_list_head
    nxt = head.next_free_block
    block.prev_free_block = head
    block.next_free_block = nxt
    head.next_free_block = block
    if nxt is not None:
        nxt.prev_free_block = block
    q.num_free_blocks += 1
