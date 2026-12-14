# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

@functools.cache
def _ensure() -> None:
    load_ops(["core"], required=True)

    @torch.library.register_fake("q36_ops::skeleton_axpby")
    def _axpby_fake(x, y, a, b):
        return torch.empty_like(x)

    @torch.library.register_fake("q36_ops::skeleton_arch")
    def _arch_fake(x):
        return x.new_empty((2,), dtype=torch.int32)

def axpby(x: torch.Tensor, y: torch.Tensor, a: float, b: float) -> torch.Tensor:

    _ensure()
    return torch.ops.q36_ops.skeleton_axpby(x, y, a, b)

def kernel_arch(x: torch.Tensor) -> tuple[int, int]:

    _ensure()
    a, s = torch.ops.q36_ops.skeleton_arch(x).tolist()
    return a, s
