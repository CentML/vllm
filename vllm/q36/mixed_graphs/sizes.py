# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.q36.flags_mixed_graphs import MIXED_GRAPH_MAX_TOKENS, MIXED_GRAPH_STRIDE

logger = init_logger(__name__)

def target_tokens(max_num_batched_tokens: int) -> int:

    v = int(MIXED_GRAPH_MAX_TOKENS.get())
    if v == 0:
        return 0
    if v < 0:
        v = max_num_batched_tokens
    return min(v, max_num_batched_tokens)

def extended_sizes(old: list[int], limit: int, dense_head: bool, stride: int = 0) -> list[int]:

    from vllm.platforms import current_platform

    top = max(old, default=0)
    if stride > 0:
        return sorted(set(old) | set(range(top + stride, limit, stride)) | {limit})
    grid = current_platform.get_prefill_cudagraph_capture_grid(limit, dense_head)
    return sorted(set(old) | {s for s in grid if top < s <= limit})

def extend(vllm_config: Any) -> bool:

    from vllm.config import CUDAGraphMode

    cc = vllm_config.compilation_config
    sc = vllm_config.scheduler_config
    limit = target_tokens(int(sc.max_num_batched_tokens))
    if limit <= 0:
        return False
    if cc.cudagraph_mode is None or cc.cudagraph_mode.mixed_mode() == CUDAGraphMode.NONE:
        return False
    old = sorted(cc.prefill_cudagraph_capture_token_sizes or [])
    if not old or old[-1] >= limit:
        return False
    new = extended_sizes(old, limit, getattr(vllm_config, "performance_mode", None) == "interactivity",
                         int(MIXED_GRAPH_STRIDE.get()))
    added = [s for s in new if s not in set(old)]
    if not added:
        return False
    cc.prefill_cudagraph_capture_token_sizes = new
    cc.max_prefill_cudagraph_capture_tokens = max(new)
    shared = sorted(set(cc.cudagraph_capture_sizes or []) | set(added))
    cc.cudagraph_capture_sizes = shared
    cc.max_cudagraph_capture_size = max(shared)
    logger.info(
        "q36 mixed graphs: prefill CUDA graph sizes extended from %d to %d tokens (%d sizes added: %s)",
        old[-1], max(new), len(added), added,
    )
    return True
