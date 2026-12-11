# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import queue
import threading
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

LOG_INTERVAL_S = 30.0
_ENGINES: dict[int, CopyEngine] = {}

def get_engine(device: int | torch.device | None = None) -> CopyEngine | None:

    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        idx = int(device)
    return _ENGINES.get(idx)

def submit_h2d(dst: Any, src: Any, sizes: Any, now: bool = False) -> None:

    eng = get_engine()
    if eng is None:
        raise RuntimeError("q36 copy engine: not installed (VLLM_Q36_LOAD_PATH)")
    eng.submit_h2d(dst, src, sizes, now=now)

def submit_d2h(dst: Any, src: Any, sizes: Any, fence: bool = True) -> None:

    eng = get_engine()
    if eng is None:
        raise RuntimeError("q36 copy engine: not installed (VLLM_Q36_LOAD_PATH)")
    eng.submit_d2h(dst, src, sizes, fence=fence)

def _batch_fn() -> Any:
    from vllm.v1.simple_kv_offload import cuda_mem_ops as cm

    if cm._batch_memcpy is None:
        cm._batch_memcpy = cm._resolve_batch_memcpy()
    return cm._batch_memcpy[0], cm._batch_memcpy[1]

def batch_copy(dst: np.ndarray, src: np.ndarray, sizes: np.ndarray, stream: torch.cuda.Stream, order: int) -> None:

    from vllm.v1.simple_kv_offload import cuda_mem_ops as cm

    n = int(len(sizes))
    if n == 0:
        return
    fn, num_attrs = _batch_fn()
    dst = np.ascontiguousarray(dst, dtype=np.uint64)
    src = np.ascontiguousarray(src, dtype=np.uint64)
    sizes = np.ascontiguousarray(sizes, dtype=np.uint64)
    attrs = cm._CUmemcpyAttributes(srcAccessOrder=order, flags=cm._batch_copy_flags)
    attrs_idx = ctypes.c_size_t(0)
    fail_idx = ctypes.c_size_t(0)
    err = fn(dst.ctypes.data, src.ctypes.data, sizes.ctypes.data, n, ctypes.addressof(attrs), ctypes.byref(attrs_idx),
             num_attrs, ctypes.byref(fail_idx), stream.cuda_stream)
    if err != 0:
        raise RuntimeError(f"q36 copy engine: batch memcpy failed: err={err} failIdx={fail_idx.value}")

class _Job:
    __slots__ = ("fn", "issued", "done", "error")

    def __init__(self, fn: Any):
        self.fn = fn
        self.issued = threading.Event()
        self.done: torch.cuda.Event | None = None
        self.error: BaseException | None = None

class CopyEngine:

    def __init__(self, gpu_caches: dict[str, torch.Tensor], cpu_caches: dict[str, torch.Tensor], device: torch.device,
                 threaded: bool = True):
        from vllm.v1.simple_kv_offload.cuda_mem_ops import (
            CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )

        assert list(gpu_caches) == list(cpu_caches)
        self.device = device
        self.order_any = CU_MEMCPY_SRC_ACCESS_ORDER_ANY
        self.order_stream = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        with torch.cuda.device(device):

            self.h2d = torch.cuda.Stream(device=device)
            self.d2h = torch.cuda.Stream(device=device)
        g = list(gpu_caches.values())
        c = list(cpu_caches.values())
        self.gpu_base = np.array([t.data_ptr() for t in g], dtype=np.uint64)
        self.cpu_base = np.array([t.data_ptr() for t in c], dtype=np.uint64)
        bpb = []
        for gt, ct in zip(g, c):
            gb, cb = gt.stride(0) * gt.element_size(), ct.stride(0) * ct.element_size()
            assert gb == cb, f"q36 copy engine: device / host block bytes differ ({gb} vs {cb})"
            bpb.append(gb)
        self.bpb = np.array(bpb, dtype=np.uint64)
        self.block_bytes = int(self.bpb.sum())
        self.num_regions = len(bpb)

        self._start: torch.cuda.Event | None = None
        self._unissued: tuple[list[int], list[int]] | None = None
        self._extra_h2d: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._extra_d2h: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
        self._landing: list[_Job] = []

        self.stats = {"pre_batches": 0, "pre_blocks": 0, "post_batches": 0, "post_blocks": 0, "h2d_bytes": 0,
                      "d2h_batches": 0, "d2h_bytes": 0, "stalls": 0, "waits": 0, "busy_s": 0.0, "steps": 0}
        self._last = dict(self.stats)
        self._timed: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._timed_lock = threading.Lock()
        self._logged_at = time.monotonic()
        self._threaded = threaded
        self._q: queue.SimpleQueue | None = None
        if threaded:
            self._q = queue.SimpleQueue()
            self._thread = threading.Thread(target=self._loop, name="q36-copy-engine", daemon=True)
            self._thread.start()
        idx = device.index if device.index is not None else torch.cuda.current_device()
        _ENGINES[idx] = self
        logger.info("q36 load path: copy engine on %s, %d regions, %.2f MiB per block, dedicated h2d / d2h streams, "
                    "one cuMemcpyBatchAsync per step and phase%s", device, self.num_regions,
                    self.block_bytes / 2**20, " (post batches issued by a copy thread)" if threaded else "")

    def _loop(self) -> None:
        from vllm.platforms import current_platform

        current_platform.set_device(self.device)
        q = self._q
        assert q is not None
        while True:
            job = q.get()
            if job is None:
                return
            try:
                job.fn(job)
            except BaseException as e:
                job.error = e
            finally:
                job.issued.set()

    def _run(self, job: _Job) -> None:
        if self._q is None:
            try:
                job.fn(job)
            finally:
                job.issued.set()
        else:
            self._q.put(job)

    def shutdown(self) -> None:
        if self._q is not None:
            self._q.put(None)
            self._thread.join(timeout=5.0)
            self._q = None
        for k, v in list(_ENGINES.items()):
            if v is self:
                del _ENGINES[k]

    def _block_ptrs(self, src_ids: list[int], dst_ids: list[int], h2d: bool) -> tuple[np.ndarray, ...]:
        s = np.asarray(src_ids, dtype=np.uint64)
        d = np.asarray(dst_ids, dtype=np.uint64)
        sb, db = (self.cpu_base, self.gpu_base) if h2d else (self.gpu_base, self.cpu_base)
        src = (sb[:, None] + s[None, :] * self.bpb[:, None]).ravel()
        dst = (db[:, None] + d[None, :] * self.bpb[:, None]).ravel()
        sizes = np.repeat(self.bpb, len(s))
        return dst, src, sizes

    def _copy(self, stream: torch.cuda.Stream, wait: torch.cuda.Event | None, parts: list[tuple], order: int,
              timed: bool = True) -> torch.cuda.Event:
        if wait is not None:
            stream.wait_event(wait)
        t0 = torch.cuda.Event(enable_timing=True) if timed else None
        if t0 is not None:
            t0.record(stream)
        for dst, src, sizes in parts:
            batch_copy(dst, src, sizes, stream, order)
        done = torch.cuda.Event(enable_timing=timed)
        done.record(stream)
        if t0 is not None:
            with self._timed_lock:
                self._timed.append((t0, done))
        return done

    def step_start(self, pre_cpu: list[int], pre_gpu: list[int], post_cpu: list[int], post_gpu: list[int]) -> None:

        cur = torch.cuda.current_stream(self.device)
        self.stats["steps"] += 1
        if self._unissued is not None or self._extra_h2d:

            self._issue_post(self._start, sync=True)
        for job in self._landing:
            job.issued.wait()
            if job.error is not None:
                raise RuntimeError("q36 copy engine: copy thread failed") from job.error
            if job.done is not None:
                if not job.done.query():
                    self.stats["stalls"] += 1
                self.stats["waits"] += 1
                cur.wait_event(job.done)
        self._landing = []
        start = torch.cuda.Event()
        start.record(cur)
        self._start = start
        if pre_cpu:
            parts = [self._block_ptrs(pre_cpu, pre_gpu, h2d=True)]
            done = self._copy(self.h2d, start, parts, self.order_any)
            cur.wait_event(done)
            self.stats["pre_batches"] += 1
            self.stats["pre_blocks"] += len(pre_cpu)
            self.stats["h2d_bytes"] += len(pre_cpu) * self.block_bytes
        self._unissued = (list(post_cpu), list(post_gpu)) if post_cpu else None
        self._maybe_log()

    def post(self) -> None:

        self._issue_post(self._start, sync=False)

    def _issue_post(self, start: torch.cuda.Event | None, sync: bool) -> None:
        parts = []
        n = 0
        if self._unissued is not None:
            cpu_ids, gpu_ids = self._unissued
            parts.append(self._block_ptrs(cpu_ids, gpu_ids, h2d=True))
            n = len(cpu_ids)
            self._unissued = None
        parts.extend(self._extra_h2d)
        self._extra_h2d = []
        d2h = self._extra_d2h
        self._extra_d2h = []
        if not parts and not d2h:
            return
        cur = torch.cuda.current_stream(self.device)
        nbytes = n * self.block_bytes + sum(int(p[2].sum()) for p in parts[1 if n else 0:])
        compute_done = None
        if d2h:
            compute_done = torch.cuda.Event()
            compute_done.record(cur)
        if sync:
            if parts:
                done = self._copy(self.h2d, start, parts, self.order_any)
                cur.wait_event(done)
                self.stats["pre_batches"] += 1
                self.stats["pre_blocks"] += n
                self.stats["h2d_bytes"] += nbytes
            if d2h:
                done = self._copy(self.d2h, compute_done, [p[:3] for p in d2h], self.order_stream)
                cur.wait_event(done)
                self._count_d2h(d2h)
            return
        if parts:
            def h2d_job(job: _Job, parts=parts) -> None:
                job.done = self._copy(self.h2d, start, parts, self.order_any)

            job = _Job(h2d_job)
            self._run(job)
            self._landing.append(job)
            self.stats["post_batches"] += 1
            self.stats["post_blocks"] += n
            self.stats["h2d_bytes"] += nbytes
        if d2h:
            fence = any(p[3] for p in d2h)

            def d2h_job(job: _Job, d2h=d2h) -> None:
                job.done = self._copy(self.d2h, compute_done, [p[:3] for p in d2h], self.order_stream)

            job = _Job(d2h_job)
            self._run(job)
            if fence:
                self._landing.append(job)
            self._count_d2h(d2h)

    def _count_d2h(self, d2h: list) -> None:
        self.stats["d2h_batches"] += 1
        self.stats["d2h_bytes"] += sum(int(p[2].sum()) for p in d2h)

    def submit_h2d(self, dst: Any, src: Any, sizes: Any, now: bool = False) -> None:
        part = (np.asarray(dst, dtype=np.uint64), np.asarray(src, dtype=np.uint64), np.asarray(sizes, dtype=np.uint64))
        if not now:
            self._extra_h2d.append(part)
            return
        cur = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(cur)
        done = self._copy(self.h2d, ev, [part], self.order_any)
        cur.wait_event(done)
        self.stats["pre_batches"] += 1
        self.stats["h2d_bytes"] += int(part[2].sum())

    def submit_d2h(self, dst: Any, src: Any, sizes: Any, fence: bool = True) -> None:
        self._extra_d2h.append((np.asarray(dst, dtype=np.uint64), np.asarray(src, dtype=np.uint64),
                                np.asarray(sizes, dtype=np.uint64), bool(fence)))

    def _resolve_timing(self) -> None:
        keep = []
        busy = 0.0
        with self._timed_lock:
            timed, self._timed = self._timed, []
        for t0, t1 in timed:
            if t1.query():
                busy += t0.elapsed_time(t1) / 1e3
            else:
                keep.append((t0, t1))
        with self._timed_lock:
            self._timed[:0] = keep
        self.stats["busy_s"] += busy

    def _maybe_log(self) -> None:
        if len(self._timed) > 64:
            self._resolve_timing()
        now = time.monotonic()
        if now - self._logged_at < LOG_INTERVAL_S:
            return
        self._resolve_timing()
        d = {k: v - self._last[k] for k, v in self.stats.items()}
        dt = now - self._logged_at
        if d["pre_batches"] or d["post_batches"] or d["d2h_batches"]:
            gb = d["h2d_bytes"] / 1e9
            logger.info(
                "q36 load path (worker), last %.0f s: %d steps, h2d %.1f GB = %.2f GB/s (%.2f GB/s while copying, "
                "%.1f s busy), %d pre batches (%d blocks), %d post batches (%d blocks), %d steps waited for post "
                "loads (%d still in flight); d2h %d batches %.1f GB",
                dt, d["steps"], gb, gb / dt, gb / d["busy_s"] if d["busy_s"] > 0 else 0.0, d["busy_s"],
                d["pre_batches"], d["pre_blocks"], d["post_batches"], d["post_blocks"], d["waits"], d["stalls"],
                d["d2h_batches"], d["d2h_bytes"] / 1e9)
        self._last = dict(self.stats)
        self._logged_at = now

_MPOL_PREFERRED = 1
_MPOL_BIND = 2
_MPOL_F_NODE = 1
_MPOL_F_ADDR = 2
_SYSCALLS = {"aarch64": {"mbind": 235, "get_mempolicy": 236}, "x86_64": {"mbind": 237, "get_mempolicy": 239}}

def _sys(name: str) -> int | None:
    import platform

    return _SYSCALLS.get(platform.machine(), {}).get(name)

def _node_cpus() -> dict[int, set[int]]:
    import glob
    import os

    out = {}
    for path in glob.glob("/sys/devices/system/node/node[0-9]*"):
        try:
            with open(os.path.join(path, "cpulist")) as f:
                txt = f.read().strip()
        except OSError:
            continue
        cpus: set[int] = set()
        for part in filter(None, txt.split(",")):
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
        if cpus:
            out[int(path.rsplit("node", 1)[1])] = cpus
    return out

def gpu_numa_node(device: torch.device | None = None) -> int | None:

    import os

    try:
        allowed = os.sched_getaffinity(0)
        nodes = {n for n, cpus in _node_cpus().items() if allowed & cpus}
        if len(nodes) == 1:
            return nodes.pop()
    except (AttributeError, OSError):
        pass
    try:
        props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
        bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            n = int(f.read().strip())
        return n if n >= 0 else None
    except (AttributeError, OSError, ValueError, RuntimeError):
        return None

def _node_room(node: int) -> int:

    free = 0
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[2] in ("MemFree:", "Inactive(file):"):
                    free += int(parts[3]) * 1024
    except OSError:
        return 0
    return free

def _gpus_on_node(node: int) -> int:

    import glob
    import os

    n = 0
    for d in glob.glob("/sys/bus/pci/devices/*"):
        try:
            with open(os.path.join(d, "vendor")) as f:
                if f.read().strip() != "0x10de":
                    continue
            with open(os.path.join(d, "class")) as f:
                if not f.read().strip().startswith("0x0302"):
                    continue
            with open(os.path.join(d, "numa_node")) as f:
                n += int(f.read().strip()) == node
        except (OSError, ValueError):
            continue
    return n

def numa_place(addr: int, nbytes: int, mode: str, node: int | None) -> str:

    if mode == "off" or node is None:
        return "off" if mode == "off" else "no node"
    nr = _sys("mbind")
    if nr is None:
        return "unsupported platform"
    if mode == "auto":
        room, gpus = _node_room(node), max(1, _gpus_on_node(node))
        mode = "bind" if room >= 1.05 * nbytes * gpus else "preferred"
        mode_note = f" (node room {room / 2**30:.0f} GiB for {gpus} engines)"
    else:
        mode_note = ""
    pol = _MPOL_BIND if mode == "bind" else _MPOL_PREFERRED
    mask = (ctypes.c_ulong * 2)()
    mask[node // 64] = 1 << (node % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.syscall(ctypes.c_long(nr), ctypes.c_void_p(addr), ctypes.c_ulong(nbytes), ctypes.c_int(pol),
                     mask, ctypes.c_ulong(129), ctypes.c_uint(0))
    if r != 0:
        return f"mbind failed (errno {ctypes.get_errno()})"
    return f"{mode} node {node}{mode_note}"

def numa_sample(addr: int, nbytes: int, samples: int = 256) -> dict[int, int]:

    nr = _sys("get_mempolicy")
    if nr is None or nbytes <= 0:
        return {}
    libc = ctypes.CDLL(None, use_errno=True)
    out: dict[int, int] = {}
    step = max(4096, (nbytes // samples) // 4096 * 4096)
    node = ctypes.c_int(-1)
    for off in range(0, nbytes, step):
        r = libc.syscall(ctypes.c_long(nr), ctypes.byref(node), None, ctypes.c_ulong(0), ctypes.c_void_p(addr + off),
                         ctypes.c_ulong(_MPOL_F_NODE | _MPOL_F_ADDR))
        if r == 0:
            out[node.value] = out.get(node.value, 0) + 1
    return out
