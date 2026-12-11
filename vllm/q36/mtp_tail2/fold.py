# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

BEGIN_COPY_MAX_Q = 16
_BEGIN_PARTS_MAX = 8
_PAD_PROGS = 8

@functools.cache
def _flags() -> tuple[bool, bool, bool]:
    from vllm.q36.flags_mtp_tail2 import mtp_tail3_flags

    _, _, begin_on, trans_on, sel_adv = mtp_tail3_flags()
    return begin_on, trans_on, sel_adv

def begin_enabled() -> bool:
    return _flags()[0]

@triton.jit
def _begin_kernel(
    last_token_indices_ptr,
    draft_current_step_ptr,
    draft_input_ids_ptr,
    draft_positions_ptr,
    draft_query_start_loc_ptr,
    draft_seq_lens_ptr,
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    draft_idx_mapping_ptr,
    max_num_reqs,
    sample_src_positions_ptr,
    sample_rows,
    src_hidden_ptr,
    src_hidden_stride,
    dst_hidden_ptr,
    dst_hidden_stride,
    hidden_size,
    num_tokens_padded,
    COPY_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HBLOCK: tl.constexpr,
):
    req_idx = tl.program_id(0)
    part = tl.program_id(1)
    num_parts = tl.num_programs(1)
    num_reqs = tl.num_programs(0)
    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    if part == 0:

        req_state_idx = tl.load(idx_mapping_ptr + req_idx)
        tl.store(draft_idx_mapping_ptr + req_idx, req_state_idx)
        query_len = query_end - query_start
        seq_len = tl.load(seq_lens_ptr + req_idx)
        num_rejected = tl.load(num_rejected_ptr + req_idx)
        query_len -= num_rejected
        num_sampled = tl.load(num_sampled_ptr + req_idx)
        if num_sampled > 0:
            next_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
        else:
            next_token = tl.load(next_prefill_tokens_ptr + req_state_idx)
        for i in range(1, query_len, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < query_len
            input_ids = tl.load(target_input_ids_ptr + query_start + block, mask=mask)
            tl.store(draft_input_ids_ptr + query_start + block - 1, input_ids, mask=mask)
        last_token_index = query_start + query_len - 1
        tl.store(last_token_indices_ptr + req_idx, last_token_index)
        tl.store(draft_input_ids_ptr + last_token_index, next_token)
        for i in range(0, query_len, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < query_len
            target_pos = tl.load(target_positions_ptr + query_start + block, mask=mask)
            tl.store(draft_positions_ptr + query_start + block, target_pos, mask=mask)

        last_pos = tl.load(target_positions_ptr + last_token_index)
        tl.store(sample_src_positions_ptr + req_idx, last_pos + 1)
        tl.store(draft_query_start_loc_ptr + req_idx, query_start)
        tl.store(draft_seq_lens_ptr + req_idx, seq_len)
        if req_idx == (num_reqs - 1):
            tl.store(draft_current_step_ptr, 0)
            for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs + 1
                tl.store(draft_query_start_loc_ptr + block, query_end, mask=mask)
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(draft_seq_lens_ptr + block, 0, mask=mask)
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(last_token_indices_ptr + block, 0, mask=mask)
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(draft_idx_mapping_ptr + block, -1, mask=mask)

            p0 = tl.load(target_positions_ptr)
            for i in range(num_reqs, sample_rows, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < sample_rows
                tl.store(sample_src_positions_ptr + block, tl.zeros([BLOCK_SIZE], dtype=tl.int64) + p0 + 1,
                         mask=mask)
    if COPY_HIDDEN:

        row_end = query_end
        if req_idx == num_reqs - 1:
            row_end = num_tokens_padded
        cols = tl.arange(0, HBLOCK)
        cm = cols < hidden_size
        for row in range(query_start + part, row_end, num_parts):
            h = tl.load(src_hidden_ptr + row.to(tl.int64) * src_hidden_stride + cols, mask=cm)
            tl.store(dst_hidden_ptr + row.to(tl.int64) * dst_hidden_stride + cols, h, mask=cm)

def begin(
    spec,
    input_batch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    sample_rows: int,
    hidden_states: torch.Tensor | None,
    num_tokens_padded: int,
    max_query_len: int,
) -> bool:

    num_reqs = input_batch.num_reqs
    ib = spec.input_buffers
    dst = spec.hidden_states
    copy = (
        hidden_states is not None
        and max_query_len <= BEGIN_COPY_MAX_Q
        and hidden_states.dim() == 2
        and hidden_states.shape[0] == num_tokens_padded
        and hidden_states.shape[1] == dst.shape[1]
        and hidden_states.dtype == dst.dtype
        and hidden_states.stride(1) == 1
        and dst.stride(1) == 1
        and num_tokens_padded <= dst.shape[0]
    )
    tail = num_tokens_padded - int(input_batch.num_tokens)
    parts = max(1, min(max_query_len + max(tail, 0), _BEGIN_PARTS_MAX)) if copy else 1
    src = hidden_states if copy else dst
    _begin_kernel[(num_reqs, parts)](
        spec.last_token_indices,
        spec.current_draft_step,
        ib.input_ids,
        ib.positions,
        ib.query_start_loc,
        ib.seq_lens,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_batch.query_start_loc,
        input_batch.seq_lens,
        spec.idx_mapping,
        spec.max_num_reqs,
        spec.sample_src_positions,
        max(int(sample_rows), num_reqs),
        src,
        src.stride(0),
        dst,
        dst.stride(0),
        dst.shape[1],
        num_tokens_padded,
        COPY_HIDDEN=copy,
        BLOCK_SIZE=1024,
        HBLOCK=triton.next_power_of_2(dst.shape[1]),
    )
    return copy

def prefill_sample_rows(spec, num_reqs: int, prefill_batch_desc) -> int:

    from vllm.config.compilation import CUDAGraphMode

    if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
        return int(prefill_batch_desc.num_reqs or min(prefill_batch_desc.num_tokens, spec.max_num_reqs))
    return num_reqs

def transition_ok(spec) -> bool:

    v = getattr(spec, "_q36_t3_trans", None)
    if v is None:
        from vllm.q36.decode_step import mtp_tail as mt
        from vllm.q36.flags_decode_step import mtp_tail_flags
        from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

        v = bool(
            _flags()[1]
            and mtp_tail_flags()[0]
            and mtp_tail2_flags()[2]
            and getattr(spec, "_q36_tail_ok", False)
            and getattr(spec, "supports_decode_metadata_update", False)
            and mt.advance_ok(spec)
        )
        if getattr(spec, "block_tables", None) is not None and getattr(spec, "attn_groups", None) is not None:
            spec._q36_t3_trans = v
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "q36 mtp-tail-3: draft loop folds begin=%s transition=%s select_advance=%s", _flags()[0], v,
                _flags()[2],
            )
    return v

def meta_buffer(spec, num_speculative_steps: int) -> torch.Tensor:

    from vllm.q36.mtp_tail2 import kernels as K2

    num_later = max(num_speculative_steps - 2, 0)
    buf = getattr(spec, "_q36_meta_slots", None)
    bt = spec.block_tables
    rows = max(int(getattr(spec, "max_num_reqs", 0) or 0), bt.slot_mappings.shape[1])
    passes = max(num_later, int(getattr(spec, "num_speculative_steps", 0) or 0) - 2, 1)
    fits = buf is not None and buf.shape[0] >= passes and buf.shape[1] == bt.num_kv_cache_groups and buf.shape[2] >= rows
    if not fits and torch.cuda.is_current_stream_capturing():
        if buf is not None:
            K2._META_OLD.append(buf)
        spec._q36_meta_slots = torch.empty(
            (passes, bt.num_kv_cache_groups, rows), dtype=bt.slot_mappings.dtype, device=bt.slot_mappings.device
        )
        return spec._q36_meta_slots
    return K2._meta_buf(spec, num_later)

@triton.jit
def _transition_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    target_seq_lens_ptr,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len,
    max_model_len_ptr,
    max_num_reqs,
    idx_mapping_ptr,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    slot_mappings_ptr,
    slot_mappings_stride,
    max_num_tokens,
    meta_ptr,
    meta_stride,
    meta_rows,
    current_draft_step_ptr,
    num_reqs,
    num_later,
    NUM_GROUPS: tl.constexpr,
    NUM_LATER: tl.constexpr,
    PAD_PROGS: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < num_reqs:
        r = pid

        draft_token = tl.load(draft_tokens_ptr + r * draft_tokens_stride)
        tl.store(input_ids_ptr + r, draft_token)
        sample_position = tl.load(sample_src_positions_ptr + r)
        tl.store(sample_src_positions_ptr + r, sample_position + 1)
        target_seq_len = tl.load(target_seq_lens_ptr + r)
        num_rejected = tl.load(num_rejected_ptr + r)
        seq_len = target_seq_len - num_rejected
        position = tl.load(positions_ptr + r)
        position = tl.minimum(position + 1, max_model_len - 1)
        tl.store(positions_ptr + r, position)
        seq_len = tl.minimum(seq_len + 1, max_model_len)
        tl.store(seq_lens_ptr + r, seq_len)
        if r == 0:
            tl.store(current_draft_step_ptr, 1)

        req_state_idx = tl.load(idx_mapping_ptr + r)
        is_real_req = req_state_idx >= 0
        mml = tl.load(max_model_len_ptr)
        for g in tl.static_range(NUM_GROUPS):
            block_table_ptr = _load_ptr(block_table_ptrs + g, tl.int32)
            block_table_stride = tl.load(block_table_strides + g)
            kv_block_size = tl.load(block_sizes + g)
            mapping_enabled = tl.load(slot_mapping_enabled + g)
            block_index = tl.where(mapping_enabled, position // kv_block_size, 0)
            block_offset = position % kv_block_size
            block_number = tl.load(
                block_table_ptr + req_state_idx * block_table_stride + block_index,
                mask=is_real_req,
                other=0,
            )
            slot_id = block_number * kv_block_size + block_offset
            slot_id = tl.where(mapping_enabled & is_real_req, slot_id, PAD_ID)
            tl.store(slot_mappings_ptr + g * slot_mappings_stride + r, slot_id)
            if NUM_LATER > 0:
                s = tl.arange(0, NUM_LATER)
                sm = s < num_later
                pos_s = tl.minimum(position + s + 1, mml - 1)
                bi = tl.where(mapping_enabled, pos_s // kv_block_size, 0)
                bo = pos_s % kv_block_size
                bn = tl.load(
                    block_table_ptr + req_state_idx * block_table_stride + bi,
                    mask=is_real_req & sm,
                    other=0,
                )
                sid = bn * kv_block_size + bo
                sid = tl.where(mapping_enabled & is_real_req, sid, PAD_ID)
                tl.store(meta_ptr + (s * NUM_GROUPS + g) * meta_stride + r, sid, mask=sm)
    elif pid == num_reqs:

        for i in range(0, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            q = tl.where(block < num_reqs, block, num_reqs)
            mask = block < max_num_reqs + 1
            tl.store(query_start_loc_ptr + block, q, mask=mask)
        for i in range(pid, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)

        if NUM_LATER > 0:
            for s in range(0, num_later):
                for g in tl.static_range(NUM_GROUPS):
                    for i in range(num_reqs, meta_rows, BLOCK_SIZE):
                        block = i + tl.arange(0, BLOCK_SIZE)
                        tl.store(meta_ptr + (s * NUM_GROUPS + g) * meta_stride + block,
                                 tl.full([BLOCK_SIZE], PAD_ID, tl.int64), mask=block < meta_rows)
    else:

        j = pid - num_reqs - 1
        g = j // PAD_PROGS
        jj = j - g * PAD_PROGS
        span = max_num_tokens - num_reqs
        chunk = (span + PAD_PROGS - 1) // PAD_PROGS
        lo = num_reqs + jj * chunk
        hi = tl.minimum(lo + chunk, max_num_tokens)
        for i in range(lo, hi, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(slot_mappings_ptr + g * slot_mappings_stride + offset, PAD_ID, mask=offset < hi)

def transition(spec, input_batch, num_rejected: torch.Tensor, num_reqs: int, num_speculative_steps: int) -> None:

    bt = spec.block_tables
    ib = spec.input_buffers
    num_later = max(num_speculative_steps - 2, 0)
    meta = meta_buffer(spec, num_speculative_steps)
    groups = bt.num_kv_cache_groups
    _transition_kernel[(num_reqs + 1 + groups * _PAD_PROGS,)](
        spec.draft_tokens[:num_reqs, 0],
        spec.draft_tokens.stride(0),
        input_batch.seq_lens,
        num_rejected,
        ib.input_ids,
        ib.positions,
        spec.sample_src_positions,
        ib.query_start_loc,
        ib.seq_lens,
        spec.max_model_len,
        spec.max_model_len_gpu,
        spec.max_num_reqs,
        spec.idx_mapping,
        bt.block_table_ptrs,
        bt.block_table_strides,
        bt.block_sizes_tensor,
        bt.slot_mapping_enabled,
        bt.slot_mappings,
        bt.slot_mappings.stride(0),
        bt.slot_mappings.shape[1],
        meta,
        meta.stride(1),
        min(meta.shape[2], spec.max_num_reqs),
        spec.current_draft_step,
        num_reqs,
        num_later,
        NUM_GROUPS=groups,
        NUM_LATER=triton.next_power_of_2(num_later) if num_later > 0 else 0,
        PAD_PROGS=_PAD_PROGS,
        PAD_ID=PAD_SLOT_ID,
        BLOCK_SIZE=1024,
    )
    spec._q36_t3_ready = True

def select_advance(spec, hidden_states: torch.Tensor, num_reqs: int, step: int, num_speculative_steps: int):

    if not _flags()[2] or getattr(spec, "q36_sampler", None) is None:
        return None
    from vllm.q36.flags_mtp_tail2 import mtp_tail2_flags

    if not mtp_tail2_flags()[2]:
        return None
    meta = getattr(spec, "_q36_meta_slots", None)
    steps = getattr(spec, "_q36_pass_steps", None)
    dst = spec.hidden_states
    bt = spec.block_tables
    if (
        meta is None
        or steps is None
        or step >= steps.shape[0]
        or hidden_states.dtype != torch.bfloat16
        or dst.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or hidden_states.shape[0] < num_reqs
        or hidden_states.shape[1] != dst.shape[1]
        or hidden_states.shape[1] % 8
        or hidden_states.shape[1] > 4096
        or hidden_states.stride(1) != 1
        or hidden_states.stride(0) % 8
        or hidden_states.data_ptr() % 16
        or dst.data_ptr() % 16
        or bt.num_kv_cache_groups > 8
        or num_speculative_steps > spec.draft_tokens.shape[1]
    ):
        return None
    return dict(
        step_t=steps[step],
        hidden_src=hidden_states,
        hidden_dst=dst,
        input_ids=spec.input_buffers.input_ids,
        positions=spec.input_buffers.positions,
        seq_lens=spec.input_buffers.seq_lens,
        step_counter=spec.current_draft_step,
        max_model_len=spec.max_model_len_gpu,
        slots=bt.slot_mappings,
        meta=meta,
        step=step,
        k=num_speculative_steps,
    )

def ensure_pass_steps(spec) -> None:

    if _flags()[2] and getattr(spec, "_q36_pass_steps", None) is None:
        n = max(int(getattr(spec, "num_speculative_steps", 1) or 1), 1)
        spec._q36_pass_steps = torch.arange(n, dtype=torch.int64, device=spec.device)
