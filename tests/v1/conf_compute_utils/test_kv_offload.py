# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.worker.test_conf_compute_streams import d2h_stream as d2h_stream
from vllm.platforms import current_platform
from vllm.v1.conf_compute_utils import kv_offload
from vllm.v1.conf_compute_utils.kv_offload import (
    CCOffloadingWorker,
    cpu_offload_worker_factory,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers


@pytest.mark.parametrize(
    ("count", "cuda", "cc"), [(0, True, True), (4, True, False), (4, False, False)]
)
def test_stock_offload_skips_driver_and_tdisp_checks(
    count, cuda, cc, monkeypatch, caplog
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr(current_platform, "is_confidential_compute", lambda: cc)
    monkeypatch.setattr(kv_offload, "_copy_threads_unavailable_reason", pytest.fail)
    assert cpu_offload_worker_factory({"copy_threads": count}) is CPUOffloadingWorker
    assert not caplog.records


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires the CUDA platform")
@pytest.mark.parametrize(
    ("driver", "tdisp", "warning"),
    [
        ("620.85.01", None, "below the required 620.85.02"),
        ("620.85.02", "Disabled", None),
        ("620.100.0", "Disabled", None),
        ("621.0", "Enabled", "TDISP must be disabled"),
        ("621.0", "FW-only", "TDISP must be disabled"),
        ("621.0", "Unknown", "TDISP must be disabled"),
        ("621.0", None, "could not verify that TDISP is disabled"),
        ("unknown", None, "could not verify the required NVIDIA driver"),
        (None, None, "could not verify the required NVIDIA driver"),
    ],
)
def test_cc_copy_thread_requirements(driver, tdisp, warning, monkeypatch, caplog):
    from vllm.platforms.cuda import pynvml

    monkeypatch.setattr(current_platform, "is_confidential_compute", lambda: True)

    def query_driver():
        if driver is None:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)
        return driver

    monkeypatch.setattr(pynvml, "nvmlSystemGetDriverVersion", query_driver)

    def query_tdisp(*args, **kwargs):
        if tdisp is None:
            raise FileNotFoundError("nvidia-smi")
        return f"TDISP Mode: {tdisp}\n"

    monkeypatch.setattr(kv_offload.subprocess, "check_output", query_tdisp)
    factory = cpu_offload_worker_factory({"copy_threads": 4})
    if warning:
        assert factory is CPUOffloadingWorker
        assert warning in caplog.text
    else:
        assert factory.func is CCOffloadingWorker
        assert not caplog.records


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA contexts")
@pytest.mark.parametrize("page_sizes", [(), (8193,), (257, 8193), (1024,) * 8])
def test_copy_threads_balance_bytes_across_page_shapes(page_sizes, monkeypatch):
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.v1.conf_compute_utils.copy_threads import CopyThreads

    # Each page has a guard byte on either end. Use separate GPU tensors so
    # advancing a source or destination past its descriptor is detectable.
    sizes = np.array(page_sizes, dtype=np.int64)
    lengths = page_sizes or (1,)
    cpu = [torch.randint(1, 127, (n + 2,), dtype=torch.int8) for n in lengths]
    with CuMemAllocator.get_instance().use_memory_pool(tag="kv_cache"):
        gpu = [torch.zeros_like(t, device="cuda:0") for t in cpu]
    gpu_ptrs = np.array([t.data_ptr() + 1 for t in gpu][: len(sizes)], dtype=np.int64)
    cpu_ptrs = np.array([t.data_ptr() + 1 for t in cpu][: len(sizes)], dtype=np.int64)
    caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(tensor=t, page_size_bytes=n)
            for t, n in zip(gpu, lengths)
        ],
        group_data_refs=[],
    )
    pool = CopyThreads(4, caches)
    worker_bytes = []
    copy = pool._copy

    def record(src, dst, sizes, store, skip, trim):
        worker_bytes.append(int(sizes.sum()) - skip - trim)
        return copy(src, dst, sizes, store, skip, trim)

    monkeypatch.setattr(pool, "_copy", record)
    try:
        for store in (False, True):
            original = [page.clone() for page in cpu]
            if store:
                for page in cpu:
                    page[1:-1].zero_()
            src, dst = (gpu_ptrs, cpu_ptrs) if store else (cpu_ptrs, gpu_ptrs)
            pool.submit(1, src, dst, sizes, store=store, expedited=False)
            pool.wait({1})
            (result,) = pool.get_finished()
            assert result.success and result.transfer_size == sum(page_sizes)
            if page_sizes:
                assert len(worker_bytes) == 4
                assert max(worker_bytes) - min(worker_bytes) <= 1
                assert sum(worker_bytes) == sum(page_sizes)
            else:
                assert not worker_bytes
            worker_bytes.clear()
            for host, device, expected in zip(cpu, gpu, original):
                if page_sizes:
                    torch.testing.assert_close(host, expected)
                    torch.testing.assert_close(device[1:-1].cpu(), expected[1:-1])
                assert device[0].item() == device[-1].item() == 0
    finally:
        pool.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA contexts")
@pytest.mark.parametrize("copy_threads", [0, 2])
@pytest.mark.parametrize("cc_enabled", [False, True], ids=["cc_off", "cc_on"])
@torch.inference_mode()
def test_load_waits_for_pending_compute_stream_writes(
    default_vllm_config, monkeypatch, request, copy_threads, cc_enabled
) -> None:
    """A host replay must land after an outstanding write on the model stream."""
    if cc_enabled:
        request.getfixturevalue("d2h_stream")  # Install the production CC patches.
    monkeypatch.setattr(
        type(current_platform),
        "is_confidential_compute",
        classmethod(lambda cls: cc_enabled),
    )
    use_threads = bool(copy_threads and cc_enabled)
    monkeypatch.setattr(kv_offload, "_copy_threads_unavailable_reason", lambda: None)
    alloc = contextlib.nullcontext()
    if use_threads:
        from vllm.device_allocator.cumem import CuMemAllocator

        alloc = CuMemAllocator.get_instance().use_memory_pool(tag="kv_cache")
    page_size = 128 * 1024
    with alloc:
        tensor = torch.full((2, page_size), 17, dtype=torch.int8, device="cuda")
    caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=page_size)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]
        ],
    )
    factory = cpu_offload_worker_factory({"copy_threads": copy_threads})
    worker = factory(kv_caches=caches, blocks_per_chunk=1, num_cpu_chunks=2)
    device_ptrs = resolve_device_pointers(
        GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)), caches
    )
    host_block = CPULoadStoreSpec([1])
    try:
        assert isinstance(worker, CCOffloadingWorker) == use_threads
        assert worker.submit_store(1, device_ptrs, host_block)
        worker.wait({1})
        assert [(r.job_id, r.success) for r in worker.get_finished()] == [(1, True)]
        for job_id, expedited in ((2, False), (3, True)):
            torch.cuda._sleep(50_000_000)
            tensor[0].zero_()
            assert worker.submit_load(job_id, host_block, device_ptrs, expedited)
            worker.wait({job_id})
            assert [(r.job_id, r.success) for r in worker.get_finished()] == [
                (job_id, True)
            ]
            assert torch.all(tensor[0] == 17)
    finally:
        worker.shutdown()


@pytest.mark.parametrize("device_sync_fails", [False, True])
def test_copy_pool_shutdown_failure_still_releases_region(
    monkeypatch, device_sync_fails
):
    worker = CCOffloadingWorker.__new__(CCOffloadingWorker)
    worker.copy_threads = MagicMock()
    worker.copy_threads.shutdown.side_effect = RuntimeError("device lost")
    worker._store_handler = MagicMock()
    worker._load_handler = MagicMock()
    worker._expedited_load_handler = MagicMock()
    region = worker._mmap_region = MagicMock()
    calls = []

    def sync():
        calls.append("sync")
        if device_sync_fails:
            raise RuntimeError("device lost")

    monkeypatch.setattr(torch.accelerator, "synchronize", sync)
    region.cleanup.side_effect = lambda: calls.append("release")
    worker.shutdown()
    assert calls == ["sync", "release"]
