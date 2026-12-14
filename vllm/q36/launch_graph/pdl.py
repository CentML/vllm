# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

from vllm.q36.flags_launch_graph import PDL
from vllm.triton_utils import tl, triton

_override: bool | None = None

@functools.cache
def _arch_ok() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 9

def enabled() -> bool:

    if _override is not None:
        return _override and _arch_ok()
    return bool(PDL) and _arch_ok()

def set_override(value: bool | None) -> None:

    global _override
    _override = value
    try:
        import torch

        from vllm.q36.launch_graph import ops_loaded

        if ops_loaded():
            torch.ops.q36_ops.graph_pdl_set_override(-1 if value is None else int(value))
    except Exception:  # noqa: BLE001 - library not built: Python side only
        pass

def triton_launch_pdl() -> bool:

    return enabled()

def cute_use_pdl() -> bool:

    return enabled()

def flashinfer_enable_pdl() -> bool:

    return enabled()

@triton.jit
def pdl_wait(launch_pdl: tl.constexpr):

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

@triton.jit
def pdl_trigger(launch_pdl: tl.constexpr):

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
