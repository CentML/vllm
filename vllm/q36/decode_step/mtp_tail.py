# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

@triton.jit
def _advance_kernel(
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
    idx_mapping_ptr,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    slot_mappings_ptr,
    slot_mappings_stride,
    num_groups,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)

    draft_token = tl.load(draft_tokens_ptr + req_idx)
    tl.store(output_draft_tokens_ptr + req_idx * output_draft_tokens_stride + step, draft_token)
    if step >= num_speculative_steps - 1:
        return
    if req_idx == 0:

        tl.store(current_draft_step_ptr, step + 1)

    sample_position = tl.load(sample_src_positions_ptr + req_idx)
    tl.store(sample_src_positions_ptr + req_idx, sample_position + 1)
    tl.store(input_ids_ptr + req_idx, draft_token)
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        hidden_states = tl.load(hidden_states_ptr + req_idx * hidden_states_stride + block, mask=mask)
        tl.store(next_input_hidden_states_ptr + req_idx * next_input_hidden_states_stride + block, hidden_states, mask=mask)

    max_model_len = tl.load(max_model_len_ptr)
    position = tl.load(positions_ptr + req_idx)
    position = tl.minimum(position + 1, max_model_len - 1)
    tl.store(positions_ptr + req_idx, position)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(seq_lens_ptr + req_idx, seq_len)

    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    is_real_req = req_state_idx >= 0
    for g in range(num_groups):
        slot_mapping_ptr = slot_mappings_ptr + g * slot_mappings_stride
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
        tl.store(slot_mapping_ptr + req_idx, slot_id)

def advance(
    spec,
    draft_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    num_reqs: int,
    step: int,
    num_speculative_steps: int,
) -> None:

    bt = spec.block_tables
    _, hidden_size = hidden_states.shape
    ib = spec.input_buffers
    _advance_kernel[(num_reqs,)](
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
        hidden_size,
        spec.max_model_len_gpu,
        step,
        num_speculative_steps,
        spec.idx_mapping,
        bt.block_table_ptrs,
        bt.block_table_strides,
        bt.block_sizes_tensor,
        bt.slot_mapping_enabled,
        bt.slot_mappings,
        bt.slot_mappings.stride(0),
        bt.num_kv_cache_groups,
        PAD_ID=PAD_SLOT_ID,
        BLOCK_SIZE=1024,
    )

@triton.jit
def _slots_and_step_kernel(
    max_num_tokens,
    idx_mapping,
    query_start_loc,
    pos,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    slot_mappings_ptr,
    slot_mappings_stride,
    current_draft_step_ptr,
    step,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):

    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride
    if (group_id == 0) & (batch_idx == 0):
        tl.store(current_draft_step_ptr, step)

    if batch_idx == tl.num_programs(1) - 1:
        actual_num_tokens = tl.load(query_start_loc + batch_idx)
        for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
        return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    mapping_enabled = tl.load(slot_mapping_enabled + group_id)

    req_state_idx = tl.load(idx_mapping + batch_idx)
    is_real_req = req_state_idx >= 0
    start_idx = tl.load(query_start_loc + batch_idx)
    end_idx = tl.load(query_start_loc + batch_idx + 1)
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

def slots_and_step(
    spec,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    step: int,
) -> None:

    bt = spec.block_tables
    num_reqs = idx_mapping.shape[0]
    _slots_and_step_kernel[(bt.num_kv_cache_groups, num_reqs + 1)](
        bt.slot_mappings.shape[1],
        idx_mapping,
        query_start_loc,
        positions,
        bt.block_table_ptrs,
        bt.block_table_strides,
        bt.block_sizes_tensor,
        bt.slot_mapping_enabled,
        bt.slot_mappings,
        bt.slot_mappings.stride(0),
        spec.current_draft_step,
        step,
        PAD_ID=PAD_SLOT_ID,
        TRITON_BLOCK_SIZE=1024,
    )

def advance_ok(spec) -> bool:

    bt = getattr(spec, "block_tables", None)
    return (
        bt is not None
        and getattr(spec, "advance_draft_positions", False)
        and getattr(bt, "cp_size", 1) == 1
        and bt.num_kv_cache_groups > 0
        and getattr(spec, "pcp_manager", None) is None
    )

@triton.jit
def _first_src_positions_kernel(positions_ptr, last_token_indices_ptr, sample_src_positions_ptr, n, BLOCK: tl.constexpr):

    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    lti = tl.load(last_token_indices_ptr + offs, mask=m, other=0)
    p = tl.load(positions_ptr + lti, mask=m, other=0)
    tl.store(sample_src_positions_ptr + offs, p + 1, mask=m)

def first_src_positions(spec, num_reqs: int) -> torch.Tensor:

    out = spec.sample_src_positions[:num_reqs]
    if num_reqs:
        block = 128 if num_reqs > 64 else 64
        _first_src_positions_kernel[(triton.cdiv(num_reqs, block),)](
            spec.input_buffers.positions, spec.last_token_indices, spec.sample_src_positions, num_reqs, BLOCK=block
        )
    return out

@triton.jit
def _first_epilogue_kernel(
    drafts_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    src_hidden_ptr,
    src_hidden_stride,
    dst_hidden_ptr,
    dst_hidden_stride,
    hidden_size,
    positions_ptr,
    sample_src_positions_ptr,
    BLOCK_SIZE: tl.constexpr,
):

    r = tl.program_id(0)
    tl.store(draft_tokens_ptr + r * draft_tokens_stride, tl.load(drafts_ptr + r))
    tl.store(positions_ptr + r, tl.load(sample_src_positions_ptr + r) - 1)
    for i in range(0, hidden_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < hidden_size
        h = tl.load(src_hidden_ptr + r * src_hidden_stride + block, mask=mask)
        tl.store(dst_hidden_ptr + r * dst_hidden_stride + block, h, mask=mask)

def first_epilogue(spec, num_reqs: int, drafts: torch.Tensor, src_hidden: torch.Tensor) -> None:
    if not num_reqs:
        return
    assert src_hidden.stride(-1) == 1 and spec.hidden_states.stride(-1) == 1
    _first_epilogue_kernel[(num_reqs,)](
        drafts,
        spec.draft_tokens,
        spec.draft_tokens.stride(0),
        src_hidden,
        src_hidden.stride(0),
        spec.hidden_states,
        spec.hidden_states.stride(0),
        src_hidden.shape[-1],
        spec.input_buffers.positions,
        spec.sample_src_positions,
        BLOCK_SIZE=1024,
    )

@triton.jit
def _prepare_prefill_inputs_idx_kernel(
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
    BLOCK_SIZE: tl.constexpr,
):

    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(draft_idx_mapping_ptr + req_idx, req_state_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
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

def prepare_prefill_inputs_idx(
    spec,
    input_batch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
) -> None:

    num_reqs = input_batch.num_reqs
    ib = spec.input_buffers
    _prepare_prefill_inputs_idx_kernel[(num_reqs,)](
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
        BLOCK_SIZE=1024,
    )

@triton.jit
def _drafted_verified_kernel(
    draft_tokens_ptr,
    draft_tokens_stride0,
    draft_tokens_stride1,
    idx_mapping_ptr,
    cu_num_logits_ptr,
    num_drafted_ptr,
    num_verified_ptr,
    n,
    num_state_rows,
    num_bonus,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = rows < n
    idx = tl.load(idx_mapping_ptr + rows, mask=m, other=0).to(tl.int64)
    idx = tl.where(idx < 0, idx + num_state_rows, idx)
    cnt = tl.zeros([BLOCK], dtype=tl.int64)
    for j in tl.static_range(K):
        tok = tl.load(draft_tokens_ptr + idx * draft_tokens_stride0 + j * draft_tokens_stride1, mask=m, other=-1)
        cnt += (tok != -1).to(tl.int64)
    c0 = tl.load(cu_num_logits_ptr + rows, mask=m, other=0)
    c1 = tl.load(cu_num_logits_ptr + rows + 1, mask=m, other=0)
    num_in_forward = (c1 - c0 - num_bonus).to(tl.int64)
    tl.store(num_drafted_ptr + rows, cnt, mask=m)
    tl.store(num_verified_ptr + rows, tl.minimum(num_in_forward, cnt), mask=m)

def drafted_verified(
    draft_tokens: torch.Tensor, idx_mapping: torch.Tensor, cu_num_logits: torch.Tensor, num_bonus: int,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    n = idx_mapping.shape[0]
    assert cu_num_logits.shape[0] == n + 1 and draft_tokens.dim() == 2
    if out is not None:
        nd, nv = out[0][:n], out[1][:n]
    else:
        nd = torch.empty(n, dtype=torch.int64, device=draft_tokens.device)
        nv = torch.empty(n, dtype=torch.int64, device=draft_tokens.device)
    if n:
        block = 128 if n > 64 else 64
        _drafted_verified_kernel[(triton.cdiv(n, block),)](
            draft_tokens,
            draft_tokens.stride(0),
            draft_tokens.stride(1),
            idx_mapping,
            cu_num_logits,
            nd,
            nv,
            n,
            draft_tokens.shape[0],
            int(num_bonus),
            K=draft_tokens.shape[1],
            BLOCK=block,
        )
    return nd, nv

def bind_runner(runner) -> bool:

    stock = runner._get_num_drafted_and_verified

    from vllm.q36 import flags_r4_tp4 as _r4t

    early_bufs = None
    if _r4t.TP4_STATS_EARLY:
        dt0 = runner.req_states.draft_tokens
        rows = int(dt0.shape[0]) + 1
        early_bufs = (torch.zeros(rows, dtype=torch.int64, device=dt0.device),
                      torch.zeros(rows, dtype=torch.int64, device=dt0.device))

    def _q36_num_drafted_and_verified(input_batch):
        if runner.speculator is None or input_batch.num_draft_tokens_per_req is None:
            return None, None
        dt = runner.req_states.draft_tokens
        if dt.dim() != 2 or dt.shape[1] == 0 or input_batch.cu_num_logits.shape[0] != input_batch.idx_mapping.shape[0] + 1:
            return stock(input_batch)
        nb = runner.model_state.num_new_sampled_tokens_per_step
        if (
            early_bufs is not None
            and getattr(runner, "_q36_tp4_sampler", None) is not None
            and input_batch.idx_mapping.shape[0] <= early_bufs[0].shape[0]
        ):
            from vllm.q36.launch_graph.whole_step import early_branch

            res = []
            ev = early_branch(lambda: res.append(
                drafted_verified(dt, input_batch.idx_mapping, input_batch.cu_num_logits, nb, out=early_bufs)))
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
                return res[0]
        return drafted_verified(dt, input_batch.idx_mapping, input_batch.cu_num_logits, nb)

    runner._get_num_drafted_and_verified = _q36_num_drafted_and_verified
    return True
