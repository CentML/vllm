# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import bisect
import ctypes
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36.ckpt_store import geometry
from vllm.q36.ckpt_store.store import OP_D2H, OP_RESTORE_D, OP_RESTORE_H, OP_SAVE

logger = init_logger(__name__)

class StoreWorker:
    def __init__(self, kv_caches: dict[str, Any], kv_cache_config: Any, regions: list[torch.Tensor] | None,
                 num_blocks: int | None = None, host: bool = True):
        cfg = kv_cache_config
        n = int(num_blocks if num_blocks is not None else cfg.num_blocks)
        r = geometry.reserved_blocks(n)
        self.num_blocks, self.reserved = n, r

        pieces = []
        off = 0
        groups = geometry.mamba_groups(cfg)
        for gi, (_, g) in enumerate(groups):
            for name in g.layer_names:
                ts = kv_caches[name]
                ts = list(ts) if isinstance(ts, (list, tuple)) else [ts]
                for t in ts:
                    if t.shape[0] < n:
                        raise RuntimeError(f"GDN cache {name} has {t.shape[0]} blocks, fewer than {n}")
                    if not t[0].is_contiguous():
                        raise RuntimeError(f"GDN cache {name}: a block's state is not contiguous {tuple(t.shape)} "
                                           f"{t.stride()}")
                    nb = t[0].numel() * t.element_size()
                    pieces.append((gi, t.data_ptr(), t.stride(0) * t.element_size(), nb, off))
                    off += nb
        self.pieces = pieces
        self.num_groups = len(groups)
        self.rec_bytes = off
        expect = geometry.record_bytes(cfg)
        if off != expect:
            raise RuntimeError(f"q36 checkpoint store: record bytes {off} on the worker, {expect} from the config")

        chunks: list[tuple[int, int]] = []
        if regions is None:
            regions = _regions(kv_caches, n)
        for reg in regions:
            bb = reg.stride(0) * reg.element_size()
            chunks.append((reg.data_ptr() + (n - r) * bb, r * bb))
        self.chunk_base = [c[0] for c in chunks]
        self.chunk_size = [c[1] for c in chunks]
        self.chunk_start = list(np.cumsum([0] + self.chunk_size[:-1]))
        arena = sum(self.chunk_size)
        self.arena_bytes = arena
        self.num_dev = arena // off if off else 0
        want = geometry.num_device_records(cfg, n)
        if self.num_dev < want:
            raise RuntimeError(f"q36 checkpoint store: arena of {arena} bytes holds {self.num_dev} records, the "
                               f"scheduler plans {want}")
        self.num_dev = want
        self.num_host = geometry.num_host_records(cfg) if host else 0
        self.host = (_alloc_host(self.num_host * off, off, regions[0].device if regions else None)
                     if self.num_host else None)
        self.host_base = self.host.data_ptr() if self.host is not None else 0
        self.stream = torch.cuda.Stream()
        self._fn = None
        self._attrs = None
        self.stats = {"steps": 0, "ops": 0, "batches": 0, "bytes": 0}
        logger.info("q36 GDN checkpoint store (worker): %d device records over %d KV regions (block ids %d..%d), %d "
                    "host records, %.2f MiB each, %d state pieces", self.num_dev, len(chunks), n - r, n - 1,
                    self.num_host, off / (1 << 20), len(pieces))

    def _arena(self, flat: int, nbytes: int, out: list[tuple[int, int, int]], rel: int) -> None:

        if flat < 0 or flat + nbytes > self.arena_bytes:
            raise RuntimeError(f"q36 checkpoint store: arena range [{flat}, {flat + nbytes}) outside "
                               f"{self.arena_bytes} bytes")
        while nbytes > 0:
            k = bisect.bisect_right(self.chunk_start, flat) - 1
            within = flat - self.chunk_start[k]
            take = min(nbytes, self.chunk_size[k] - within)
            out.append((self.chunk_base[k] + within, take, rel))
            flat += take
            rel += take
            nbytes -= take

    def _block_to_rec(self, block_ids: tuple[int, ...], rec: int, dst: list, src: list, size: list,
                      reverse: bool) -> None:
        base = rec * self.rec_bytes
        for gi, ptr, stride, nb, off in self.pieces:
            bptr = ptr + block_ids[gi] * stride
            parts: list[tuple[int, int, int]] = []
            self._arena(base + off, nb, parts, 0)
            for aptr, take, rel in parts:
                if reverse:
                    dst.append(bptr + rel)
                    src.append(aptr)
                else:
                    dst.append(aptr)
                    src.append(bptr + rel)
                size.append(take)

    def _check(self, rec: int | None = None, hrec: int | None = None) -> None:
        if rec is not None and not 0 <= rec < self.num_dev:
            raise RuntimeError(f"q36 checkpoint store: device record {rec} of {self.num_dev}")
        if hrec is not None and not 0 <= hrec < self.num_host:
            raise RuntimeError(f"q36 checkpoint store: host record {hrec} of {self.num_host}")

    def _host_to_blocks(self, hrec: int, block_ids: tuple[int, ...], dst: list, src: list, size: list) -> None:
        hb = self.host_base + hrec * self.rec_bytes
        for gi, ptr, stride, nb, off in self.pieces:
            dst.append(ptr + block_ids[gi] * stride)
            src.append(hb + off)
            size.append(nb)

    def _rec_to_host(self, rec: int, hrec: int, dst: list, src: list, size: list) -> None:
        parts: list[tuple[int, int, int]] = []
        self._arena(rec * self.rec_bytes, self.rec_bytes, parts, 0)
        hb = self.host_base + hrec * self.rec_bytes
        for aptr, take, rel in parts:
            dst.append(hb + rel)
            src.append(aptr)
            size.append(take)

    @staticmethod
    def _resources(op: tuple) -> tuple[set, set]:
        kind = op[0]
        if kind == OP_SAVE:
            return {("b", b) for b in op[1]}, {("d", op[2])}
        if kind == OP_RESTORE_D:
            return {("d", op[1])}, {("b", b) for b in op[2]}
        if kind == OP_RESTORE_H:
            return {("h", op[1])}, {("b", b) for b in op[2]}
        return {("d", op[1])}, {("h", op[2])}

    def _emit(self, op: tuple, dst: list, src: list, size: list) -> None:
        kind = op[0]
        if kind == OP_SAVE:
            self._check(rec=op[2])
            self._block_to_rec(op[1], op[2], dst, src, size, reverse=False)
        elif kind == OP_RESTORE_D:
            self._check(rec=op[1])
            self._block_to_rec(op[2], op[1], dst, src, size, reverse=True)
        elif kind == OP_RESTORE_H:
            if self.host is None:
                raise RuntimeError("host restore without host records")
            self._check(hrec=op[1])
            self._host_to_blocks(op[1], op[2], dst, src, size)
        elif kind == OP_D2H:
            if self.host is None:
                raise RuntimeError("D2H without host records")
            self._check(rec=op[1], hrec=op[2])
            self._rec_to_host(op[1], op[2], dst, src, size)
        else:
            raise RuntimeError(f"unknown checkpoint op {op!r}")

    def _batch(self, dst: list, src: list, size: list) -> None:
        if not dst:
            return
        if self._fn is None:
            from vllm.v1.simple_kv_offload import cuda_mem_ops as cmo

            if cmo._batch_memcpy is None:
                cmo._batch_memcpy = cmo._resolve_batch_memcpy()
            self._fn, self._num_attrs = cmo._batch_memcpy
            self._attrs = cmo._CUmemcpyAttributes(srcAccessOrder=cmo.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                                                  flags=cmo._batch_copy_flags)
            self._attrs_idx = ctypes.c_size_t(0)
            self._fail = ctypes.c_size_t(0)
        d = np.asarray(dst, dtype=np.uint64)
        s = np.asarray(src, dtype=np.uint64)
        z = np.asarray(size, dtype=np.uint64)
        err = self._fn(d.ctypes.data, s.ctypes.data, z.ctypes.data, len(d), ctypes.addressof(self._attrs),
                       ctypes.byref(self._attrs_idx), self._num_attrs, ctypes.byref(self._fail),
                       self.stream.cuda_stream)
        if err != 0:
            raise RuntimeError(f"q36 checkpoint store: batch memcpy failed: err={err} failIdx={self._fail.value}")
        self.stats["batches"] += 1
        self.stats["bytes"] += int(z.sum())

    def _run(self, ops: list[tuple]) -> None:
        dst: list[int] = []
        src: list[int] = []
        size: list[int] = []
        reads: set = set()
        writes: set = set()
        for op in ops:
            r, w = self._resources(op)
            if (r & writes) or (w & (reads | writes)):
                self._batch(dst, src, size)
                dst, src, size = [], [], []
                reads, writes = set(), set()
            self._emit(op, dst, src, size)
            reads |= r
            writes |= w
        self._batch(dst, src, size)
        self.stats["ops"] += len(ops)

    def run(self, pre: list[tuple] | None, post: list[tuple] | None) -> None:
        if not pre and not post:
            return
        cur = torch.cuda.current_stream()
        s = self.stream
        s.wait_stream(cur)
        if pre:
            self._run(pre)
            cur.wait_stream(s)
        if post:
            self._run(post)
        self.stats["steps"] += 1

def _alloc_host(nbytes: int, rec_bytes: int, device: Any) -> torch.Tensor:

    try:
        from vllm.q36 import flags_load_path
        from vllm.utils.host_memory import pin_tensor
        from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

        numa = flags_load_path.HOST_KV_NUMA.get()
        kwargs = {"q36_numa": (numa, device)} if numa != "off" and device is not None else {}
        buf = alloc_host_buffer(nbytes, None, **kwargs)

        chunk = max(1, (1 << 30) // rec_bytes) * rec_bytes
        for start in range(0, buf.numel(), chunk):
            pin_tensor(buf[start : start + chunk])
        logger.info("q36 GDN checkpoint store: %.1f GiB of host records (NUMA %s)", nbytes / 2**30, numa)
        return buf.view(torch.uint8)
    except (ImportError, AttributeError, TypeError):
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

def _regions(kv_caches: dict[str, Any], num_blocks: int) -> list[torch.Tensor]:

    seen = set()
    out = []
    for v in kv_caches.values():
        ts = list(v) if isinstance(v, (list, tuple)) else [v]
        for t in ts:
            st = t.untyped_storage()
            key = st.data_ptr()
            if key in seen:
                continue
            seen.add(key)
            raw = torch.empty(0, dtype=torch.uint8, device=t.device).set_(st)
            bb = raw.numel() // num_blocks
            out.append(raw[: bb * num_blocks].view(num_blocks, bb))
    return out

def wrap_worker(handler: Any) -> None:

    if getattr(handler, "_q36_ckpt_wrapped", False):
        return
    handler._q36_ckpt_wrapped = True
    reg, preempt = handler.register_kv_caches, handler.handle_preemptions
    state: dict[str, Any] = {"w": None}

    def register_kv_caches(kv_caches: dict[str, Any]) -> None:
        reg(kv_caches)
        regions = list(getattr(handler, "gpu_kv_caches", {}).values()) or None
        state["w"] = StoreWorker(kv_caches, handler.kv_cache_config, regions)

    def handle_preemptions(metadata: Any) -> None:
        w = state["w"]
        if w is not None and metadata is not None:
            pre = getattr(metadata, "q36_ckpt_pre", None)
            post = getattr(metadata, "q36_ckpt_post", None)
            if (pre or post) and not getattr(metadata, "q36_ckpt_done", False):
                w.run(pre, post)
                metadata.q36_ckpt_done = True
        return preempt(metadata)

    handler.register_kv_caches = register_kv_caches
    handler.handle_preemptions = handle_preemptions
    handler.q36_ckpt_state = state
