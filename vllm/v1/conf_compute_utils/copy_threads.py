# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy CPU KV blocks on threads with independent CUDA contexts."""

import itertools
import os
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial

import numpy as np
import torch
from cuda.bindings import driver as cu

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import get_allowed_cpu_list
from vllm.v1.kv_offload.base import CanonicalKVCaches, TransferResult

logger = init_logger(__name__)


def _check(result):
    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"KV copy driver error: {status}")
    return values[0] if values else None


def _copy_cpus(device: int, count: int) -> list[int | None]:
    node = current_platform.get_device_numa_node(device)
    cores = {}
    for cpu in get_allowed_cpu_list():
        if node is None or cpu.numa_node == node:
            cores.setdefault((cpu.numa_node, cpu.physical_core), cpu.id)
    return sorted(cores.values())[-count:] if len(cores) >= count else [None] * count


class CopyThreads:
    """One dispatcher preserves transfer order and prioritizes expedited loads."""

    def __init__(self, count: int, caches: CanonicalKVCaches):
        tensors = [entry.tensor for entry in caches.tensors]
        self.device = tensors[0].get_device()
        for ptr in {t.untyped_storage().data_ptr() for t in tensors}:
            status, handle = cu.cuMemRetainAllocationHandle(ptr)
            if status != cu.CUresult.CUDA_SUCCESS:
                raise ValueError(
                    "KV copy threads require VMM-backed KV storage. "
                    "For fixed-size caches use --enable-cumem-allocator."
                )
            _check(cu.cuMemRelease(handle))

        self.count = count
        self.local = threading.local()
        self.jobs: dict[int, Future[TransferResult]] = {}
        self.queue: queue.PriorityQueue[tuple[int, int, Callable[[], None] | None]] = (
            queue.PriorityQueue()
        )
        self.sequence = itertools.count()
        # Create contexts eagerly so startup errors surface before accepting jobs.
        # Restore the model's context after creating each copy stream.
        with ExitStack() as cleanup:
            workers = []
            for cpu in _copy_cpus(self.device, count):
                ctx = _check(cu.cuCtxCreate(None, 0, self.device))
                cleanup.callback(lambda ctx=ctx: _check(cu.cuCtxDestroy(ctx)))
                try:
                    stream = _check(cu.cuStreamCreate(1))
                    workers.append((ctx, stream, cpu))
                finally:
                    _check(cu.cuCtxPopCurrent())
            assignments = iter(workers)

            def bind_worker():
                ctx, self.local.stream, cpu = next(assignments)
                _check(cu.cuCtxSetCurrent(ctx))
                if cpu is not None:
                    os.sched_setaffinity(0, {cpu})

            self.workers = cleanup.enter_context(
                ThreadPoolExecutor(
                    count, initializer=bind_worker, thread_name_prefix="kv-copy"
                )
            )
            self.dispatcher = threading.Thread(
                target=self._dispatch, name="kv-dispatch", daemon=True
            )
            self.dispatcher.start()
            self.cleanup = cleanup.pop_all()
        logger.info("Using %d KV copy threads on CUDA device %d", count, self.device)

    def _copy(self, src, dst, sizes, store, skip, trim):
        # Only the boundary descriptors can straddle two workers' byte ranges.
        src, dst, sizes = src.tolist(), dst.tolist(), sizes.tolist()
        src[0] += skip
        dst[0] += skip
        sizes[0] -= skip
        sizes[-1] -= trim
        attr = cu.CUmemcpyAttributes()
        order = cu.CUmemcpySrcAccessOrder
        attr.srcAccessOrder = (
            order.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            if store
            else order.CU_MEMCPY_SRC_ACCESS_ORDER_ANY
        )

        def pointers(array):
            return [cu.CUdeviceptr(p) for p in array]

        stream = self.local.stream
        try:
            _check(
                cu.cuMemcpyBatchAsync(
                    pointers(dst),
                    pointers(src),
                    sizes,
                    len(sizes),
                    [attr],
                    [0],
                    1,
                    stream,
                )
            )
        finally:
            _check(cu.cuStreamSynchronize(stream))

    def submit(
        self,
        job_id: int,
        src: np.ndarray,
        dst: np.ndarray,
        sizes: np.ndarray,
        store: bool,
        expedited: bool,
    ) -> None:
        ready = torch.cuda.Event(blocking=True)
        ready.record(torch.cuda.current_stream(self.device))
        future = self.jobs[job_id] = Future()
        task = partial(self._transfer, future, job_id, ready, src, dst, sizes, store)
        self.queue.put((0 if expedited else 1, next(self.sequence), task))

    def _dispatch(self):
        while (task := self.queue.get()[2]) is not None:
            task()
            del task

    def _transfer(self, future, job_id, ready, src, dst, sizes, store):
        try:
            ready.synchronize()
            start = time.perf_counter()
            ends = sizes.cumsum(dtype=np.uint64)
            total = int(ends[-1]) if len(ends) else 0
            count = min(self.count, total)
            bounds = [i * total // count for i in range(count)] + [total]
            copies = []
            try:
                for begin, end in itertools.pairwise(bounds):
                    first, last = ends.searchsorted([begin, end - 1], side="right")
                    span = slice(first, last + 1)
                    skip = begin - (int(ends[first]) - int(sizes[first]))
                    trim = int(ends[last]) - end
                    copies.append(
                        self.workers.submit(
                            self._copy,
                            src[span],
                            dst[span],
                            sizes[span],
                            store,
                            skip,
                            trim,
                        )
                    )
            finally:
                wait(copies)
            for copy in copies:
                copy.result()
            result = TransferResult(job_id, True, total, time.perf_counter() - start)
        except Exception:
            logger.exception("KV transfer %d failed", job_id)
            result = TransferResult(job_id, False)
        future.set_result(result)

    def get_finished(self) -> list[TransferResult]:
        done = [key for key, future in self.jobs.items() if future.done()]
        return [self.jobs.pop(key).result() for key in done]

    def wait(self, job_ids: set[int]) -> None:
        wait([self.jobs[key] for key in job_ids if key in self.jobs])

    def shutdown(self) -> None:
        self.queue.put((2, next(self.sequence), None))
        self.dispatcher.join()
        self.cleanup.close()
