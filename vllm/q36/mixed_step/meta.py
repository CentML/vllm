# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from vllm.q36 import flags_mixed_step as FM

_ON: bool | None = None
STATS = {"regroup": 0, "with_checkpoint": 0}

def enabled() -> bool:
    global _ON
    if _ON is None:
        _ON = bool(FM.GDN_META_REGROUP.get())
    return _ON

def supports(builder: Any, md: Any) -> bool:

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    return (
        isinstance(builder, GDNAttentionMetadataBuilder)
        and getattr(builder, "_q36", False)
        and md.num_prefills > 0
        and md.num_decodes == 0
        and md.write_pos_d is None
        and md.aiter_checkpoint_chunk_indices is None
        and not builder.plan_flashinfer_kda_checkpoints
        and builder.plan_flashinfer_checkpoints
    )

def regroup(builder: Any, md: Any, m: Any) -> Any:

    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.attention.backends.gdn_attn import GDNFlashInferCheckpointPlan, plan_flashinfer_checkpoints
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    aligned = getattr(builder, "mamba_aligned_state_indices", None)
    if aligned is not None:
        bt = aligned[: m.num_reqs]
    else:
        bt = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            builder.kv_cache_spec,
            builder.vllm_config.cache_config.enable_prefix_caching,
            builder.num_speculative_blocks,
        )
    masks = md.spec_sequence_masks_cpu
    spec_idx = q36_slots = None
    if masks is None:
        non_spec = bt[:, 0]
        request_rows = list(range(m.num_reqs))
    else:
        spec_idx = bt[masks, : builder.num_spec + 1]
        non_spec = bt[~masks, 0]
        request_rows = (~masks).nonzero().flatten().tolist()
        if md.q36_rslots is not None:
            q36_slots = spec_idx[: md.num_spec_decodes, 0].contiguous()
    plan = None
    checkpoint = builder.checkpoint_builder.build(m, request_rows)
    if checkpoint is not None:

        num_prefill_rows = md.prefill_query_start_loc.shape[0] - 1
        every_n, cu_starts, rows, slots = plan_flashinfer_checkpoints(
            checkpoint.offsets, checkpoint.query_lens[-num_prefill_rows:]
        )
        t = async_tensor_h2d(cu_starts + rows + (slots or []), m.query_start_loc.device, torch.int64)
        s0 = len(cu_starts) + len(rows)
        plan = GDNFlashInferCheckpointPlan(
            every_n_tokens=every_n,
            num_checkpoints=sum(1 for offset in checkpoint.offsets if offset),
            cu_starts=t[: len(cu_starts)],
            rows=t[len(cu_starts) : s0],
            slots=None if slots is None else t[s0:],
        )
    STATS["regroup"] += 1
    STATS["with_checkpoint"] += checkpoint is not None
    return replace(
        md,
        spec_state_indices_tensor=spec_idx,
        non_spec_state_indices_tensor=non_spec,
        prefill_state_indices=non_spec,
        checkpoint=checkpoint,
        flashinfer_checkpoint_plan=plan,
        q36_slots=q36_slots if masks is not None else md.q36_slots,
    )
