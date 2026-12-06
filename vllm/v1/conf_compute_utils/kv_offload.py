# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU KV offload worker for CUDA Confidential Computing."""

from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.worker import (
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
)

logger = init_logger(__name__)


def cpu_offload_worker_factory(
    extra_config: Mapping[str, object],
) -> Callable[..., CPUOffloadingWorker]:
    count = extra_config.get("copy_threads", 0)
    if type(count) is not int or count < 0:
        raise ValueError("copy_threads must be a nonnegative integer")
    if count == 0:
        return CPUOffloadingWorker
    if not current_platform.is_cuda():
        raise ValueError("KV copy threads require CUDA")
    return partial(_create_worker, count)


def _create_worker(count: int, **kwargs) -> CPUOffloadingWorker:
    if current_platform.is_confidential_compute():
        return CCOffloadingWorker(count, **kwargs)
    return CPUOffloadingWorker(**kwargs)


class CCOffloadingWorker(CPUOffloadingWorker):
    def __init__(self, count: int, *, kv_caches: CanonicalKVCaches, **kwargs):
        from vllm.v1.conf_compute_utils.copy_threads import CopyThreads

        super().__init__(kv_caches=kv_caches, **kwargs)
        self.copy_threads = CopyThreads(count, kv_caches)

    def _submit(
        self,
        handler: SingleDirectionOffloadingHandler,
        job_id: int,
        ptrs: DevicePointers,
        spec: LoadStoreSpec,
        expedited: bool,
    ) -> bool:
        assert isinstance(spec, BlockIDsLoadStoreSpec)
        # The queued transfer owns its arrays until the copy threads finish.
        capacity = handler._estimate_max_copy_ops(ptrs.group_block_counts)
        src = np.empty(capacity, dtype=np.uint64)
        dst = np.empty_like(src)
        sizes = np.empty(capacity, dtype=np.int64)
        n, _ = handler._fill_ops(ptrs, spec, src, dst, sizes)
        self.copy_threads.submit(
            job_id, src[:n], dst[:n], sizes[:n], handler.device_to_cpu, expedited
        )
        return True

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        return self._submit(self._store_handler, job_id, device_ptrs, dst_spec, False)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        return self._submit(
            self._load_handler, job_id, device_ptrs, src_spec, expedited
        )

    def get_finished(self) -> list[TransferResult]:
        return self.copy_threads.get_finished()

    def wait(self, job_ids: set[int]) -> None:
        self.copy_threads.wait(job_ids)

    def shutdown(self) -> None:
        try:
            self.copy_threads.shutdown()
        except Exception:
            logger.exception("Failed to shut down KV copy threads")
            if self._mmap_region is not None:
                try:
                    torch.accelerator.synchronize()
                except Exception:
                    logger.warning(
                        "Device sync after KV copy thread failure failed", exc_info=True
                    )
        finally:
            super().shutdown()
