# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

@triton.jit
def _copy_words_kernel(src0, dst0, n0, src1, dst1, n1, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    for i in range(0, n0, BLOCK):
        m = i + off < n0
        tl.store(dst0 + i + off, tl.load(src0 + i + off, mask=m), mask=m)
    for i in range(0, n1, BLOCK):
        m = i + off < n1
        tl.store(dst1 + i + off, tl.load(src1 + i + off, mask=m), mask=m)

def _words(t: torch.Tensor) -> torch.Tensor:
    assert t.is_contiguous() and (t.numel() * t.element_size()) % 4 == 0
    return t.view(-1).view(torch.int32)

def copy_words(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:

    assert 1 <= len(pairs) <= 2
    args = []
    for dst, src in pairs:
        assert dst.shape == src.shape and dst.dtype == src.dtype
        s, d = _words(src), _words(dst)
        args += [s, d, s.numel()]
    if len(pairs) == 1:
        args += [args[0], args[1], 0]
    _copy_words_kernel[(1,)](*args, BLOCK=256)
