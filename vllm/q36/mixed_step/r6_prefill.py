# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np
import torch

_RING = 4
from vllm.q36.flags_r6_prefill import R6_PREFILL_PREP_FAST as _PF_FLAG  # noqa: E402

_PREP_FAST = bool(_PF_FLAG)

class ZeroRing:
    def __init__(self, zeroer: Any, cap: int = 8192) -> None:
        self.zeroer = zeroer
        self.cap = cap
        dev = zeroer.device
        self.host = [torch.empty(cap, dtype=torch.int64, pin_memory=True) for _ in range(_RING)]
        self.host_np = [t.numpy() for t in self.host]
        self.dev = [torch.empty(cap, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.copied = [torch.cuda.Event() for _ in range(_RING)]
        self.used = [False] * _RING
        self.slot = 0
        self.steps = 0

    def zero_block_ids(self, block_ids: list[int]) -> None:
        z = self.zeroer
        meta = z._meta
        if not block_ids or meta is None:
            return
        n = len(block_ids)
        if n > self.cap:
            z.zero_block_ids(block_ids)
            return
        from vllm.v1.worker.utils import _zero_kv_blocks_kernel

        seg_addrs, seg_block_strides, seg_page_sizes, max_chunks, blk_size, n_segs = meta
        s = self.slot
        self.slot = (s + 1) % _RING
        if self.used[s]:
            self.copied[s].synchronize()
        self.host_np[s][:n] = np.asarray(block_ids, dtype=np.int64)
        idx = self.dev[s][:n]
        idx.copy_(self.host[s][:n], non_blocking=True)
        self.copied[s].record()
        self.used[s] = True
        if _PREP_FAST:
            from vllm.q36.mixed_step.r6_triton import prep_launcher

            prep_launcher("zero").launch(
                (n, n_segs, max_chunks), idx.device.index, {}, seg_addrs_ptr=seg_addrs,
                seg_block_strides_ptr=seg_block_strides, seg_page_sizes_ptr=seg_page_sizes, block_ids_ptr=idx,
                BLOCK_SIZE=blk_size,
            )
        else:
            _zero_kv_blocks_kernel[(n, n_segs, max_chunks)](
                seg_addrs,
                seg_block_strides,
                seg_page_sizes,
                idx,
                BLOCK_SIZE=blk_size,
            )
        self.steps += 1
