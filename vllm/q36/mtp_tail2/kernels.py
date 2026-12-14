# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID as PAD_SLOT_ID_
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

_G3_BLOCK = 2048

@triton.jit
def _gather3_kernel(
    rows_ptr,
    n_src,
    a_out, a_in, a_ld, a_cols,
    b_out, b_in, b_ld, b_cols,
    c_out, c_in, c_ld, c_cols,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    which = tl.program_id(1)
    cb = tl.program_id(2)
    src = tl.load(rows_ptr + r).to(tl.int64)
    src = tl.where(src < 0, src + n_src, src)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    if which == 0:
        m = cols < a_cols
        v = tl.load(a_in + src * a_ld + cols, mask=m)
        tl.store(a_out + r.to(tl.int64) * a_cols + cols, v, mask=m)
    elif which == 1:
        m = cols < b_cols
        v = tl.load(b_in + src * b_ld + cols, mask=m)
        tl.store(b_out + r.to(tl.int64) * b_cols + cols, v, mask=m)
    else:
        m = cols < c_cols
        v = tl.load(c_in + src * c_ld + cols, mask=m)
        tl.store(c_out + r.to(tl.int64) * c_cols + cols, v, mask=m)

def _rows2d(x: torch.Tensor) -> torch.Tensor | None:

    if x.dim() == 0:
        return None
    v = x.reshape(x.shape[0], -1) if x.dim() != 2 else x
    if v.dim() != 2 or (v.shape[1] > 1 and v.stride(1) != 1) or not v.is_cuda:
        return None
    if x.dim() > 2 and not x[0].is_contiguous():
        return None
    return v

def gather3(rows: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
            c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    n = rows.shape[0]
    views = [_rows2d(t) for t in (a, b, c)]
    if (
        any(v is None for v in views)
        or not (a.shape[0] == b.shape[0] == c.shape[0])
        or rows.dim() != 1
        or n == 0
    ):
        return a.index_select(0, rows), b.index_select(0, rows), c.index_select(0, rows)
    outs = [torch.empty((n, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in (a, b, c)]
    va, vb, vc = views
    max_cols = max(va.shape[1], vb.shape[1], vc.shape[1])
    grid = (n, 3, triton.cdiv(max_cols, _G3_BLOCK))
    _gather3_kernel[grid](
        rows, a.shape[0],
        outs[0], va, va.stride(0), va.shape[1],
        outs[1], vb, vb.stride(0), vb.shape[1],
        outs[2], vc, vc.stride(0), vc.shape[1],
        BLOCK=_G3_BLOCK,
    )
    return outs[0], outs[1], outs[2]

@triton.jit
def _store_drafts_kernel(
    req_drafts_ptr,
    req_stride,
    num_req_rows,
    idx_ptr,
    drafts_ptr,
    drafts_stride,
    num_spec,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    i = tl.load(idx_ptr + r).to(tl.int64)
    i = tl.where(i < 0, i + num_req_rows, i)
    cols = tl.arange(0, BLOCK)
    m = cols < K
    v = tl.load(drafts_ptr + r * drafts_stride + cols, mask=m)
    tail = cols >= num_spec
    v = tl.where(tail, -1, v)
    tl.store(drafts_ptr + r * drafts_stride + cols, v, mask=m & tail)
    tl.store(req_drafts_ptr + i * req_stride + cols, v, mask=m)

def store_drafts(req_drafts: torch.Tensor, idx_mapping: torch.Tensor, drafts: torch.Tensor, num_spec: int) -> bool:

    n, k = drafts.shape
    if (
        n == 0
        or req_drafts.dim() != 2
        or req_drafts.shape[1] != k
        or req_drafts.dtype != drafts.dtype
        or req_drafts.stride(1) != 1
        or (k > 1 and drafts.stride(1) != 1)
        or idx_mapping.dim() != 1
        or idx_mapping.shape[0] != n
    ):
        return False
    _store_drafts_kernel[(n,)](
        req_drafts,
        req_drafts.stride(0),
        req_drafts.shape[0],
        idx_mapping,
        drafts,
        drafts.stride(0),
        num_spec,
        K=k,
        BLOCK=max(triton.next_power_of_2(k), 16),
    )
    return True

_META_PAD_PROGS = 8

@triton.jit
def _meta_slots_kernel(
    max_num_tokens,
    idx_mapping,
    query_start_loc,
    pos,
    max_model_len_ptr,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    slot_mappings_ptr,
    slot_mappings_stride,
    meta_ptr,
    meta_stride,
    current_draft_step_ptr,
    step,
    num_reqs,
    num_later,
    NUM_GROUPS: tl.constexpr,
    NUM_LATER: tl.constexpr,
    PAD_PROGS: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    group_id = tl.program_id(0)
    p = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride
    if (group_id == 0) & (p == 0):
        tl.store(current_draft_step_ptr, step)

    if p >= num_reqs:

        j = p - num_reqs
        actual_num_tokens = tl.load(query_start_loc + num_reqs)
        span = max_num_tokens - actual_num_tokens
        chunk = (span + PAD_PROGS - 1) // PAD_PROGS
        lo = actual_num_tokens + j * chunk
        hi = tl.minimum(lo + chunk, max_num_tokens)
        for i in range(lo, hi, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < hi)
        return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    mapping_enabled = tl.load(slot_mapping_enabled + group_id)

    req_state_idx = tl.load(idx_mapping + p)
    is_real_req = req_state_idx >= 0
    start_idx = tl.load(query_start_loc + p)
    end_idx = tl.load(query_start_loc + p + 1)

    for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        positions = tl.load(pos + offset, mask=offset < end_idx, other=0)
        block_indices = tl.where(mapping_enabled, positions // kv_block_size, 0)
        block_offsets = positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
        slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)

    if NUM_LATER > 0:
        max_model_len = tl.load(max_model_len_ptr)
        p1 = tl.load(pos + p)
        s = tl.arange(0, NUM_LATER)
        sm = s < num_later
        position = tl.minimum(p1 + s + 1, max_model_len - 1)
        block_index = tl.where(mapping_enabled, position // kv_block_size, 0)
        block_offset = position % kv_block_size
        block_number = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_index,
            mask=is_real_req & sm,
            other=0,
        )
        slot_id = block_number * kv_block_size + block_offset
        slot_id = tl.where(mapping_enabled & is_real_req, slot_id, PAD_ID)
        tl.store(meta_ptr + (s * NUM_GROUPS + group_id) * meta_stride + p, slot_id, mask=sm)

_META_OLD: list[torch.Tensor] = []

def _meta_buf(spec, num_later: int) -> torch.Tensor:

    bt = spec.block_tables
    buf = getattr(spec, "_q36_meta_slots", None)
    rows = max(int(getattr(spec, "max_num_reqs", 0) or 0), bt.slot_mappings.shape[1])
    passes = max(num_later, int(getattr(spec, "num_speculative_steps", 0) or 0) - 2, 1)
    if buf is None or buf.shape[0] < passes or buf.shape[1] != bt.num_kv_cache_groups or buf.shape[2] < rows:
        if buf is not None:
            _META_OLD.append(buf)
        buf = torch.full(
            (passes, bt.num_kv_cache_groups, rows), PAD_SLOT_ID_, dtype=bt.slot_mappings.dtype,
            device=bt.slot_mappings.device,
        )
        spec._q36_meta_slots = buf
    return buf

def meta_slots_and_step(spec, idx_mapping: torch.Tensor, query_start_loc: torch.Tensor, positions: torch.Tensor,
                        step: int, num_speculative_steps: int) -> None:

    bt = spec.block_tables
    num_reqs = idx_mapping.shape[0]
    num_later = max(num_speculative_steps - 2, 0)
    meta = _meta_buf(spec, num_later)
    _meta_slots_kernel[(bt.num_kv_cache_groups, num_reqs + _META_PAD_PROGS)](
        bt.slot_mappings.shape[1],
        idx_mapping,
        query_start_loc,
        positions,
        spec.max_model_len_gpu,
        bt.block_table_ptrs,
        bt.block_table_strides,
        bt.block_sizes_tensor,
        bt.slot_mapping_enabled,
        bt.slot_mappings,
        bt.slot_mappings.stride(0),
        meta,
        meta.stride(1),
        spec.current_draft_step,
        step,
        num_reqs,
        num_later,
        NUM_GROUPS=bt.num_kv_cache_groups,
        NUM_LATER=triton.next_power_of_2(num_later) if num_later > 0 else 0,
        PAD_PROGS=_META_PAD_PROGS,
        PAD_ID=PAD_SLOT_ID_,
        TRITON_BLOCK_SIZE=1024,
    )

@triton.jit
def _advance_meta_kernel(
    output_draft_tokens_ptr,
    output_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len_ptr,
    step,
    num_speculative_steps,
    slot_mappings_ptr,
    slot_mappings_stride,
    meta_ptr,
    meta_stride,
    NUM_GROUPS: tl.constexpr,
    GROUPS_P2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):

    req_idx = tl.program_id(0)
    draft_token = tl.load(draft_tokens_ptr + req_idx)
    if step >= num_speculative_steps - 1:
        tl.store(output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step, draft_token)
        return
    g = tl.arange(0, GROUPS_P2)
    gm = g < NUM_GROUPS
    slots = tl.load(meta_ptr + ((step - 1) * NUM_GROUPS + g) * meta_stride + req_idx, mask=gm)
    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    max_model_len = tl.load(max_model_len_ptr)
    position = tl.load(positions_ptr + req_idx)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    hb = tl.arange(0, BLOCK_SIZE)
    hm = hb < hidden_size
    h = tl.load(hidden_states_ptr + req_idx * hidden_states_stride + hb, mask=hm)
    tl.store(output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step, draft_token)
    if req_idx == 0:
        tl.store(current_draft_step_ptr, step + 1)
    tl.store(slot_mappings_ptr + g * slot_mappings_stride + req_idx, slots, mask=gm)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)
    tl.store(input_ids_ptr + req_idx, draft_token)
    tl.store(positions_ptr + req_idx, tl.minimum(position + 1, max_model_len - 1))
    tl.store(seq_lens_ptr + req_idx, tl.minimum(seq_len + 1, max_model_len))
    tl.store(next_input_hidden_states_ptr + req_idx * next_input_hidden_states_stride + hb, h, mask=hm)
    for i in range(BLOCK_SIZE, hidden_size, BLOCK_SIZE):
        block = i + hb
        mask = block < hidden_size
        hh = tl.load(hidden_states_ptr + req_idx * hidden_states_stride + block, mask=mask)
        tl.store(next_input_hidden_states_ptr + req_idx * next_input_hidden_states_stride + block, hh, mask=mask)

def advance_meta(spec, draft_tokens: torch.Tensor, hidden_states: torch.Tensor, num_reqs: int, step: int,
                 num_speculative_steps: int) -> None:

    bt = spec.block_tables
    ib = spec.input_buffers
    meta = spec._q36_meta_slots
    _advance_meta_kernel[(num_reqs,)](
        spec.draft_tokens,
        spec.draft_tokens.stride(0),
        spec.hidden_states,
        spec.hidden_states.stride(0),
        ib.input_ids,
        ib.positions,
        spec.sample_src_positions,
        ib.seq_lens,
        draft_tokens,
        spec.current_draft_step,
        hidden_states,
        hidden_states.stride(0),
        hidden_states.shape[1],
        spec.max_model_len_gpu,
        step,
        num_speculative_steps,
        bt.slot_mappings,
        bt.slot_mappings.stride(0),
        meta,
        meta.stride(1),
        NUM_GROUPS=bt.num_kv_cache_groups,
        GROUPS_P2=max(triton.next_power_of_2(bt.num_kv_cache_groups), 2),
        BLOCK_SIZE=min(max(triton.next_power_of_2(hidden_states.shape[1]), 128), 4096),
    )
