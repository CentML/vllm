# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

from vllm.triton_utils import tl, triton

_CACHE: dict[tuple, tuple] = {}

def _layout(kv_caches: list[torch.Tensor], num_blocks: int) -> tuple:

    from vllm.v1.worker.utils import _block_copy_runs, copy_kv_cache_blocks_inplace  # noqa: F401

    block_views: list[torch.Tensor] = []
    seen: set[tuple] = set()
    copied_storages: set[tuple] = set()
    for cache in kv_caches:
        key = (cache.device, cache.data_ptr(), tuple(cache.shape), tuple(cache.stride()), cache.element_size())
        if key in seen:
            continue
        seen.add(key)
        kernel_blocks_per_block, remainder = divmod(cache.shape[0], num_blocks)
        assert remainder == 0
        storage = cache.untyped_storage()
        storage_key = (cache.device, storage.data_ptr())
        scheduler_block_stride = cache.stride(0) * cache.element_size() * kernel_blocks_per_block
        if storage.nbytes() == num_blocks * scheduler_block_stride:
            if storage_key in copied_storages:
                continue
            copied_storages.add(storage_key)
            blocks = torch.empty(0, dtype=torch.uint8, device=cache.device)
            blocks.set_(storage)
            blocks = blocks.view(num_blocks, -1)
        else:
            blocks = cache.unflatten(0, (num_blocks, kernel_blocks_per_block))
        block_views.append(blocks)

    per_view = []
    for blocks in block_views:
        r = _block_copy_runs(blocks, np.zeros((2, 1), dtype=np.int64))
        base = int(blocks.data_ptr())
        offs = r[0] - base
        per_view.append((base, blocks.stride(0) * blocks.element_size(), offs.astype(np.int64), int(r[2][0])))
    return tuple(per_view), (block_views[0].device if block_views else None)

def copy_blocks(kv_caches: Iterable[torch.Tensor], num_blocks: int, kv_cache_block_copies: Sequence) -> None:

    if not kv_cache_block_copies:
        return
    caches = list(kv_caches)
    key = (id(kv_caches), len(caches), num_blocks, tuple(c.data_ptr() for c in caches[:1]))
    hit = _CACHE.get(key)
    if hit is None:
        hit = _CACHE[key] = _layout(caches, num_blocks)
    per_view, device = hit
    if not per_view:
        return
    if device.type != "cuda":
        from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

        copy_kv_cache_blocks_inplace(caches, num_blocks, kv_cache_block_copies)
        return
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.utils import _copy_runs_kernel

    ids = np.array(kv_cache_block_copies, dtype=np.int64).T
    assert not np.intersect1d(*ids).size, "Chained block copies"
    parts = []
    for base, bstride, offs, run_bytes in per_view:

        src = (base + ids[0][:, None] * bstride + offs[None, :]).ravel()
        dst = (base + ids[1][:, None] * bstride + offs[None, :]).ravel()
        parts.append(np.stack([src, dst, np.full(src.shape, run_bytes, dtype=np.int64)]))
    runs = np.concatenate(parts, axis=1)
    bits = int(np.bitwise_or.reduce(runs, axis=None))
    word_bytes = min(8, bits & -bits)
    runs[2] //= word_bytes
    block = 4096
    _copy_runs_kernel[(runs.shape[1], triton.cdiv(int(runs[2].max()), block))](
        async_tensor_h2d(runs, device=device),
        runs.shape[1],
        WORD={8: tl.int64, 4: tl.int32, 2: tl.int16, 1: tl.int8}[word_bytes],
        BLOCK=block,
    )
