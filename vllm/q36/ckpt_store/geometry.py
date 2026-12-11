# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

def fraction() -> float:
    from vllm.q36.flags_gdn_ckpt import CKPT_STORE_FRACTION

    return float(CKPT_STORE_FRACTION.get())

def host_fraction() -> float:
    from vllm.q36.flags_gdn_ckpt import CKPT_STORE_HOST_FRACTION

    return float(CKPT_STORE_HOST_FRACTION.get())

def enabled() -> bool:
    from vllm.q36.flags_gdn_ckpt import CKPT_STORE

    return bool(CKPT_STORE)

def reserved_blocks(num_blocks: int) -> int:

    return int(math.floor(fraction() * num_blocks))

def mamba_groups(kv_cache_config: Any) -> list[tuple[int, Any]]:
    from vllm.v1.core.kv_cache_utils import is_mamba_group

    return [(gid, g) for gid, g in enumerate(kv_cache_config.kv_cache_groups) if is_mamba_group(g)]

def state_bytes(spec: Any) -> int:
    n = 0
    for shape, dtype in zip(spec.shapes, spec.dtypes):
        n += math.prod(shape) * dtype.itemsize
    return n

def record_bytes(kv_cache_config: Any) -> int:

    total = 0
    for _, g in mamba_groups(kv_cache_config):
        for name in g.layer_names:
            total += state_bytes(g.kv_cache_specs[name])
    return total

def block_bytes(kv_cache_config: Any) -> int:

    return max((g.page_size_bytes for g in kv_cache_config.kv_cache_groups if g.kv_cache_specs), default=0)

def num_device_records(kv_cache_config: Any, num_blocks: int) -> int:
    rb = record_bytes(kv_cache_config)
    if rb <= 0:
        return 0
    return reserved_blocks(num_blocks) * block_bytes(kv_cache_config) // rb

def host_bytes() -> int:
    from vllm.q36.kv_capacity.host_tier import resolve_gib

    gib = float(resolve_gib())
    return int(gib * host_fraction() * (1 << 30)) if gib > 0 else 0

def num_host_records(kv_cache_config: Any) -> int:
    rb = record_bytes(kv_cache_config)
    return host_bytes() // rb if rb > 0 else 0
