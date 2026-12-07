# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU KV offload worker for CUDA Confidential Computing."""

import subprocess
from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import torch
from packaging.version import InvalidVersion, Version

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

_MIN_DRIVER = "620.85.02"


def _copy_threads_unavailable_reason() -> str | None:
    from vllm.platforms.cuda import pynvml, with_nvml_context

    try:
        driver = with_nvml_context(pynvml.nvmlSystemGetDriverVersion)()
        if Version(driver) < Version(_MIN_DRIVER):
            return f"NVIDIA driver {driver} is below the required {_MIN_DRIVER}"
    except (pynvml.NVMLError, InvalidVersion) as exc:
        return f"could not verify the required NVIDIA driver {_MIN_DRIVER}: {exc}"

    # The vendored NVML bindings do not expose the R620 TDISP state query.
    try:
        status = subprocess.check_output(
            ["nvidia-smi", "conf-compute", "--get-tdisp-mode"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"could not verify that TDISP is disabled: {exc}"
    label, _, mode = status.partition(":")
    if label.strip() != "TDISP Mode" or mode.strip() != "Disabled":
        return f"TDISP must be disabled (nvidia-smi reported {status!r})"
    return None


def cpu_offload_worker_factory(
    extra_config: Mapping[str, object],
) -> Callable[..., CPUOffloadingWorker]:
    count = extra_config.get("copy_threads", 0)
    if type(count) is not int or count < 0:
        raise ValueError("copy_threads must be a nonnegative integer")
    if not (
        count
        and current_platform.is_cuda()
        and current_platform.is_confidential_compute()
    ):
        return CPUOffloadingWorker
    reason = _copy_threads_unavailable_reason()
    if reason is not None:
        logger.warning_once("Using standard KV offload because %s.", reason)
        return CPUOffloadingWorker
    return partial(CCOffloadingWorker, count)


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
