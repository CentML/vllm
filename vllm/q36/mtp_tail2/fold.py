# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36.launch_graph.pdl import pdl_trigger, pdl_wait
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

    dl_ptrs,
    dl_ints,
    dl_pad_rows,
    COPY_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HBLOCK: tl.constexpr,
    DL: tl.constexpr = False,
    NUM_PASS: tl.constexpr = 0,
    NUM_PASS_P2: tl.constexpr = 1,
    NUM_GROUPS: tl.constexpr = 1,
    K_DRAFTS: tl.constexpr = 1,
    KBT: tl.constexpr = False,
    BPK: tl.constexpr = 1,
    PAD_ID: tl.constexpr = -1,
):
    req_idx = tl.program_id(0)
    part = tl.program_id(1)
    num_parts = tl.num_programs(1)
    num_reqs = tl.num_programs(0)
    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    if DL:
        num_parts = num_parts - 1
        dl_ld = tl.load(dl_ints + 0)
        draft_tokens_stride = tl.load(dl_ints + 1)
        if part == num_parts:
            dl_pos_ptr = _load_ptr(dl_ptrs + 0, tl.int64)
            dl_seq_ptr = _load_ptr(dl_ptrs + 1, tl.int32)
            dl_key_ptr = _load_ptr(dl_ptrs + 2, tl.int64)
            dl_slots_ptr = _load_ptr(dl_ptrs + 3, tl.int64)
            max_model_len_ptr = _load_ptr(dl_ptrs + 4, tl.int32)
            block_table_ptrs = _load_ptr(dl_ptrs + 5, tl.uint64)
            block_table_strides = _load_ptr(dl_ptrs + 6, tl.int64)
            block_sizes = _load_ptr(dl_ptrs + 7, tl.int32)
            slot_mapping_enabled = _load_ptr(dl_ptrs + 8, tl.int1)
            draft_tokens_ptr = _load_ptr(dl_ptrs + 9, tl.int64)

            num_rejected = tl.load(num_rejected_ptr + req_idx)
            last_pos = tl.load(target_positions_ptr + query_end - 1 - num_rejected)
            _dl_rows(req_idx, last_pos, tl.load(seq_lens_ptr + req_idx) - num_rejected,
                     tl.load(idx_mapping_ptr + req_idx), dl_pos_ptr, dl_seq_ptr, dl_key_ptr, dl_slots_ptr, dl_ld,
                     tl.load(max_model_len_ptr), block_table_ptrs, block_table_strides, block_sizes,
                     slot_mapping_enabled, NUM_PASS, NUM_PASS_P2, NUM_GROUPS, PAD_ID)
            if req_idx == num_reqs - 1:
                _dl_pad(num_reqs, dl_pad_rows, dl_seq_ptr, dl_slots_ptr, dl_ld, draft_tokens_ptr,
                        draft_tokens_stride, NUM_PASS, NUM_GROUPS, PAD_ID, BLOCK_SIZE)
            return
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
    if KBT:
        _dl_kbt(req_idx, part, num_parts, _load_ptr(dl_ptrs + 10, tl.int32), tl.load(dl_ints + 2),
                _load_ptr(dl_ptrs + 11, tl.int32), tl.load(dl_ints + 3).to(tl.int32), _load_ptr(dl_ptrs + 12, tl.int32),
                tl.load(dl_ints + 4), tl.load(dl_ints + 5), BPK, BLOCK_SIZE)
    if COPY_HIDDEN:

        row_end = query_end
        if req_idx == num_reqs - 1:
            row_end = num_tokens_padded
        cols = tl.arange(0, HBLOCK)
        cm = cols < hidden_size
        for row in range(query_start + part, row_end, num_parts):
            h = tl.load(src_hidden_ptr + row.to(tl.int64) * src_hidden_stride + cols, mask=cm)
            tl.store(dst_hidden_ptr + row.to(tl.int64) * dst_hidden_stride + cols, h, mask=cm)

_GDN_MAX_Q = 7
_GDN_REPLAY_CAP = 16

@triton.jit
def _setup_kernel(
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
    dl_ptrs,
    dl_ints,
    dl_pad_rows,

    pu_num_computed_ptr,
    pu_bin_counts_ptr,
    pu_bin_counts_stride,
    pu_sampled_ptr,
    pu_sampled_stride,
    pu_all_ids_ptr,
    pu_all_ids_stride,
    pu_total_len_ptr,
    pu_bin_mask_ptr,
    pu_bin_mask_stride,

    pb_n_commit_ptr,
    pb_ring_len_ptr,
    pb_decoded_ptr,
    pb_idx_ptr,
    pb_num_sampled_ptr,
    pb_state_col_ptr,
    pb_table_ptr,
    pb_count_ptr,
    pb_block,
    na_idx_ptr,
    na_ptr,
    COPY_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HBLOCK: tl.constexpr,
    DL: tl.constexpr,
    NUM_PASS: tl.constexpr,
    NUM_PASS_P2: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    K_DRAFTS: tl.constexpr,
    KBT: tl.constexpr,
    BPK: tl.constexpr,
    PAD_ID: tl.constexpr,
    PU_BLOCK: tl.constexpr,
    PUB: tl.constexpr,
    NA: tl.constexpr,
    MAX_Q: tl.constexpr,
    REPLAY_CAP: tl.constexpr,
    launch_pdl: tl.constexpr,
):

    pdl_wait(launch_pdl)
    pdl_trigger(launch_pdl)
    req_idx = tl.program_id(0)
    part = tl.program_id(1)
    num_parts = tl.num_programs(1) - 1
    num_reqs = tl.num_programs(0)
    if part == num_parts:

        req_state_idx = tl.load(idx_mapping_ptr + req_idx)
        if req_state_idx < 0:
            return
        off = tl.arange(0, PU_BLOCK)
        total_len = tl.load(pu_total_len_ptr + req_state_idx)
        num_sampled = tl.load(num_sampled_ptr + req_idx)
        sm = off < num_sampled
        toks = tl.load(pu_sampled_ptr + req_idx * pu_sampled_stride + off, mask=sm, other=0)
        if num_sampled > 0:
            last = tl.load(pu_sampled_ptr + req_idx * pu_sampled_stride + num_sampled - 1)
            tl.store(last_sampled_ptr + req_state_idx, last)
            tl.store(pu_total_len_ptr + req_state_idx, total_len + num_sampled)
        tl.store(pu_all_ids_ptr + req_state_idx * pu_all_ids_stride + total_len + off, toks, mask=sm)
        if pu_bin_counts_ptr is not None:
            tl.atomic_add(pu_bin_counts_ptr + req_state_idx * pu_bin_counts_stride + toks,
                          tl.full([PU_BLOCK], 1, tl.int32), mask=sm)
        if pu_bin_mask_ptr is not None:
            tl.atomic_or(pu_bin_mask_ptr + req_state_idx * pu_bin_mask_stride + toks // 32,
                         (1 << (toks % 32)).to(tl.int32), mask=sm)
        query_start = tl.load(query_start_loc_ptr + req_idx)
        query_end = tl.load(query_start_loc_ptr + req_idx + 1)
        num_rejected = tl.load(num_rejected_ptr + req_idx)
        computed_delta = (query_end - query_start) - num_rejected
        nc_old = tl.load(pu_num_computed_ptr + req_state_idx)
        nc_new = nc_old + computed_delta
        if computed_delta != 0:
            tl.store(pu_num_computed_ptr + req_state_idx, nc_new)
        num_computed = tl.where(computed_delta != 0, nc_new, nc_old).to(pu_num_computed_ptr.dtype.element_ty)

        if NA:
            na_r = tl.load(na_idx_ptr + req_idx)
            if na_r >= 0:
                tl.store(na_ptr + na_r, tl.maximum(num_sampled, 1))

        if PUB:
            r = tl.load(pb_idx_ptr + req_idx)
            if r >= 0:
                if tl.load(pb_decoded_ptr + r) != 0:
                    tl.store(pb_decoded_ptr + r, 0)
                    ns = tl.load(pb_num_sampled_ptr + req_idx)
                    n = tl.maximum(tl.minimum(tl.maximum(ns, 0), MAX_Q), 1)
                    blk = tl.maximum(pb_block, 1)
                    pos = num_computed.to(tl.int32)
                    b = pos - (pos % blk)
                    crossed = (pb_block > 0) & (b > pos - n)
                    if crossed:
                        i = tl.atomic_add(pb_count_ptr, 1)
                        h_base = tl.minimum(tl.maximum(tl.load(pb_ring_len_ptr + r), 0), REPLAY_CAP)
                        run_col = tl.load(pb_state_col_ptr + r)
                        e = tl.arange(0, 8)
                        v = tl.where(e == 0, r, 0)
                        v = tl.where(e == 1, n, v)
                        v = tl.where(e == 2, h_base, v)
                        v = tl.where(e == 3, pos, v)
                        v = tl.where(e == 4, run_col, v)
                        v = tl.where(e == 5, pos // blk - 1, v)
                        tl.store(pb_table_ptr + i.to(tl.int64) * 8 + e, v.to(tl.int32))
                        tl.store(pb_n_commit_ptr + r, 0)
                        tl.store(pb_ring_len_ptr + r, 0)
                    else:
                        tl.store(pb_n_commit_ptr + r, n)
        return

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    if DL:
        num_parts = num_parts - 1
        dl_ld = tl.load(dl_ints + 0)
        draft_tokens_stride = tl.load(dl_ints + 1)
        if part == num_parts:
            dl_pos_ptr = _load_ptr(dl_ptrs + 0, tl.int64)
            dl_seq_ptr = _load_ptr(dl_ptrs + 1, tl.int32)
            dl_key_ptr = _load_ptr(dl_ptrs + 2, tl.int64)
            dl_slots_ptr = _load_ptr(dl_ptrs + 3, tl.int64)
            max_model_len_ptr = _load_ptr(dl_ptrs + 4, tl.int32)
            block_table_ptrs = _load_ptr(dl_ptrs + 5, tl.uint64)
            block_table_strides = _load_ptr(dl_ptrs + 6, tl.int64)
            block_sizes = _load_ptr(dl_ptrs + 7, tl.int32)
            slot_mapping_enabled = _load_ptr(dl_ptrs + 8, tl.int1)
            draft_tokens_ptr = _load_ptr(dl_ptrs + 9, tl.int64)
            num_rejected = tl.load(num_rejected_ptr + req_idx)
            last_pos = tl.load(target_positions_ptr + query_end - 1 - num_rejected)
            _dl_rows(req_idx, last_pos, tl.load(seq_lens_ptr + req_idx) - num_rejected,
                     tl.load(idx_mapping_ptr + req_idx), dl_pos_ptr, dl_seq_ptr, dl_key_ptr, dl_slots_ptr, dl_ld,
                     tl.load(max_model_len_ptr), block_table_ptrs, block_table_strides, block_sizes,
                     slot_mapping_enabled, NUM_PASS, NUM_PASS_P2, NUM_GROUPS, PAD_ID)
            if req_idx == num_reqs - 1:
                _dl_pad(num_reqs, dl_pad_rows, dl_seq_ptr, dl_slots_ptr, dl_ld, draft_tokens_ptr,
                        draft_tokens_stride, NUM_PASS, NUM_GROUPS, PAD_ID, BLOCK_SIZE)
            return
    if part == 0:
        req_state_idx = tl.load(idx_mapping_ptr + req_idx)
        tl.store(draft_idx_mapping_ptr + req_idx, req_state_idx)
        query_len = query_end - query_start
        seq_len = tl.load(seq_lens_ptr + req_idx)
        num_rejected = tl.load(num_rejected_ptr + req_idx)
        query_len -= num_rejected
        num_sampled = tl.load(num_sampled_ptr + req_idx)
        if num_sampled > 0:
            last = tl.load(pu_sampled_ptr + req_idx * pu_sampled_stride + num_sampled - 1)
            next_token = last.to(last_sampled_ptr.dtype.element_ty).to(tl.int32)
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
    if KBT:
        _dl_kbt(req_idx, part, num_parts, _load_ptr(dl_ptrs + 10, tl.int32), tl.load(dl_ints + 2),
                _load_ptr(dl_ptrs + 11, tl.int32), tl.load(dl_ints + 3).to(tl.int32), _load_ptr(dl_ptrs + 12, tl.int32),
                tl.load(dl_ints + 4), tl.load(dl_ints + 5), BPK, BLOCK_SIZE)
    if COPY_HIDDEN:
        row_end = query_end
        if req_idx == num_reqs - 1:
            row_end = num_tokens_padded
        cols = tl.arange(0, HBLOCK)
        cm = cols < hidden_size
        for row in range(query_start + part, row_end, num_parts):
            h = tl.load(src_hidden_ptr + row.to(tl.int64) * src_hidden_stride + cols, mask=cm)
            tl.store(dst_hidden_ptr + row.to(tl.int64) * dst_hidden_stride + cols, h, mask=cm)

def _same(a, b) -> bool:
    return a is b or (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.data_ptr() == b.data_ptr()
                      and a.shape == b.shape and a.dtype == b.dtype)

def _setup_args(p, input_batch, num_sampled, num_rejected, last_sampled) -> dict | None:

    pu = p.pu
    if not (
        _same(pu["idx_mapping"], input_batch.idx_mapping)
        and _same(pu["num_sampled"], num_sampled)
        and _same(pu["num_rejected"], num_rejected)
        and _same(pu["query_start_loc"], input_batch.query_start_loc)
        and _same(pu["last_sampled_tokens"], last_sampled)
        and pu["draft_tokens"] is None
        and pu["idx_mapping"].shape[0] == input_batch.num_reqs
    ):
        return None
    pb = p.pub
    na = p.na
    bc, bm = pu["output_bin_counts"], pu["output_bin_mask"]
    st, at = pu["sampled_tokens"], pu["all_token_ids"]
    a = dict(
        pu_num_computed_ptr=pu["num_computed_tokens"],
        pu_bin_counts_ptr=bc,
        pu_bin_counts_stride=bc.stride(0) if bc is not None else 0,
        pu_sampled_ptr=st,
        pu_sampled_stride=st.stride(0),
        pu_all_ids_ptr=at,
        pu_all_ids_stride=at.stride(0),
        pu_total_len_ptr=pu["total_len"],
        pu_bin_mask_ptr=bm,
        pu_bin_mask_stride=bm.stride(0) if bm is not None else 0,
        PU_BLOCK=triton.next_power_of_2(max(st.shape[1], 1)),
        PUB=pb is not None,
        NA=na is not None,
        na_idx_ptr=na["idx"] if na is not None else pu["total_len"],
        na_ptr=na["num_accepted"] if na is not None else pu["total_len"],
        MAX_Q=_GDN_MAX_Q,
        REPLAY_CAP=_GDN_REPLAY_CAP,
    )
    if pb is not None:
        if pb["block"] and not _same(pb["num_computed"], pu["num_computed_tokens"]):
            return None
        ns = pb["num_sampled"]
        a.update(pb_n_commit_ptr=pb["n_commit"], pb_ring_len_ptr=pb["ring_len"], pb_decoded_ptr=pb["decoded"],
                 pb_idx_ptr=pb["idx"], pb_num_sampled_ptr=ns,
                 pb_state_col_ptr=pb["state_col"] if pb["block"] else pb["n_commit"], pb_table_ptr=pb["table"],
                 pb_count_ptr=pb["count"], pb_block=int(pb["block"]))
    else:
        z = pu["total_len"]
        a.update(pb_n_commit_ptr=z, pb_ring_len_ptr=z, pb_decoded_ptr=z, pb_idx_ptr=z, pb_num_sampled_ptr=z,
                 pb_state_col_ptr=z, pb_table_ptr=z, pb_count_ptr=z, pb_block=0)
    return a

@functools.cache
def _setup_pdl() -> dict:
    from vllm.q36.launch_graph.pdl import triton_launch_pdl

    return {"launch_pdl": True} if triton_launch_pdl() else {"launch_pdl": False}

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
    decode_rows: int | None = None,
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

    dl = dl_args(spec) if dl_ok(spec) and decode_rows is not None else None
    if dl is not None and dl["kbt"] is not None:
        parts = max(parts, min(_BEGIN_PARTS_MAX, triton.cdiv(dl["kbt_cols"] * dl["bpk"], 1024)))

    from vllm.q36.mtp_tail2 import setup as _r5_setup

    r5 = _r5_setup.pending()
    r5_args = _setup_args(r5, input_batch, num_sampled, num_rejected, last_sampled) if r5 is not None else None
    if r5 is not None:
        if r5_args is None:
            _r5_setup.flush()
            r5 = None
        else:
            r5 = _r5_setup.take()
    kernel = _begin_kernel if r5 is None else _setup_kernel
    extra = {} if r5 is None else {**r5_args, **_setup_pdl()}
    dl_kw = _dl_kernel_args(spec, dl, max(int(decode_rows or 0), num_reqs)) if dl is not None else _DL_NONE
    if r5 is not None and dl is None:
        dl_kw = dict(_DL_NONE, DL=False, NUM_PASS=0, NUM_PASS_P2=1, NUM_GROUPS=1, K_DRAFTS=1, KBT=False, BPK=1,
                     PAD_ID=-1)
    kernel[(num_reqs, parts + (1 if dl is not None else 0) + (1 if r5 is not None else 0))](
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
        **dl_kw,
        **extra,
        COPY_HIDDEN=copy,
        BLOCK_SIZE=1024,
        HBLOCK=triton.next_power_of_2(dst.shape[1]),
    )
    if r5 is not None:
        _r5_setup.after_fused(r5)
    spec._q36_dl_begun = dl is not None
    spec._q36_dl_pad = max(int(decode_rows or 0), num_reqs) if dl is not None else 0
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

def dl_init(spec) -> None:

    from vllm.q36.flags_mtp_tail2 import draft_loop_flag

    if draft_loop_flag() and getattr(spec, "_q36_dl_steps", None) is None:
        n = max(int(getattr(spec, "num_speculative_steps", 1) or 1), 1)
        spec._q36_dl_steps = torch.arange(n, dtype=torch.int64, device=spec.device)

def ensure_pass_steps(spec) -> None:

    if _flags()[2] and getattr(spec, "_q36_pass_steps", None) is None:
        n = max(int(getattr(spec, "num_speculative_steps", 1) or 1), 1)
        spec._q36_pass_steps = torch.arange(n, dtype=torch.int64, device=spec.device)

@triton.jit
def _dl_rows(r, last_pos, base_seq, req_state_idx, dl_pos_ptr, dl_seq_ptr, dl_key_ptr, dl_slots_ptr, dl_ld, mml,
             block_table_ptrs, block_table_strides, block_sizes, slot_mapping_enabled, NUM_PASS: tl.constexpr,
             PP: tl.constexpr, NUM_GROUPS: tl.constexpr, PAD_ID: tl.constexpr):

    is_real_req = req_state_idx >= 0
    s = 1 + tl.arange(0, PP)
    sm = s <= NUM_PASS
    position = tl.minimum(last_pos + s, mml.to(tl.int64) - 1)
    tl.store(dl_pos_ptr + s * dl_ld + r, position, mask=sm)
    tl.store(dl_seq_ptr + s * dl_ld + r, tl.minimum(base_seq + s, mml).to(tl.int32), mask=sm)
    tl.store(dl_key_ptr + s * dl_ld + r, last_pos + 1 + s, mask=sm)
    for g in tl.static_range(NUM_GROUPS):
        block_table_ptr = _load_ptr(block_table_ptrs + g, tl.int32)
        block_table_stride = tl.load(block_table_strides + g)
        kv_block_size = tl.load(block_sizes + g)
        mapping_enabled = tl.load(slot_mapping_enabled + g)
        block_index = tl.where(mapping_enabled, position // kv_block_size, 0)
        block_offset = position % kv_block_size
        block_number = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_index,
            mask=is_real_req & sm,
            other=0,
        )
        slot_id = block_number * kv_block_size + block_offset
        slot_id = tl.where(mapping_enabled & is_real_req, slot_id, PAD_ID)
        tl.store(dl_slots_ptr + ((s - 1) * NUM_GROUPS + g) * dl_ld + r, slot_id, mask=sm)

@triton.jit
def _dl_pad(lo, hi, dl_seq_ptr, dl_slots_ptr, dl_ld, draft_tokens_ptr, draft_tokens_stride, NUM_PASS: tl.constexpr,
            NUM_GROUPS: tl.constexpr, PAD_ID: tl.constexpr, BLOCK: tl.constexpr):

    for i in range(lo, hi, BLOCK):
        rows = i + tl.arange(0, BLOCK)
        m = rows < hi
        for s in tl.static_range(1, NUM_PASS + 1):
            tl.store(dl_seq_ptr + s * dl_ld + rows, tl.zeros([BLOCK], dtype=tl.int32) + (s - 1), mask=m)
            for g in tl.static_range(NUM_GROUPS):
                tl.store(dl_slots_ptr + ((s - 1) * NUM_GROUPS + g) * dl_ld + rows,
                         tl.full([BLOCK], PAD_ID, tl.int64), mask=m)
        tl.store(draft_tokens_ptr + rows.to(tl.int64) * draft_tokens_stride, tl.zeros([BLOCK], dtype=tl.int64), mask=m)

@triton.jit
def _dl_kbt(r, part, num_parts, kbt_ptr, kbt_stride, kbt_off_ptr, kbt_mul, in_bt_ptr, in_bt_stride, cols,
            BPK: tl.constexpr, BLOCK: tl.constexpr):

    total = cols * BPK
    for e0 in range(part * BLOCK, total, num_parts * BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        m = e < total
        c = e // BPK
        o = e - c * BPK
        b = tl.load(in_bt_ptr + r.to(tl.int64) * in_bt_stride + c, mask=m, other=0)
        off = tl.load(kbt_off_ptr + o, mask=m, other=0)
        tl.store(kbt_ptr + r.to(tl.int64) * kbt_stride + e, off + b * kbt_mul, mask=m)

@triton.jit
def _dl_meta_kernel(
    keys_ptr,
    target_seq_lens_ptr,
    num_rejected_ptr,
    idx_mapping_ptr,
    dl_pos_ptr,
    dl_seq_ptr,
    dl_key_ptr,
    dl_slots_ptr,
    dl_ld,
    dl_pad_rows,
    max_model_len_ptr,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    draft_tokens_ptr,
    draft_tokens_stride,
    num_reqs,
    WARM: tl.constexpr,
    NUM_PASS: tl.constexpr,
    NUM_PASS_P2: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    K_DRAFTS: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):

    pid = tl.program_id(0)
    if pid < num_reqs:
        if not WARM:
            last_pos = tl.load(keys_ptr + pid) - 1
            base_seq = tl.load(target_seq_lens_ptr + pid) - tl.load(num_rejected_ptr + pid)
            _dl_rows(pid, last_pos, base_seq, tl.load(idx_mapping_ptr + pid), dl_pos_ptr, dl_seq_ptr, dl_key_ptr,
                     dl_slots_ptr, dl_ld, tl.load(max_model_len_ptr), block_table_ptrs, block_table_strides,
                     block_sizes, slot_mapping_enabled, NUM_PASS, NUM_PASS_P2, NUM_GROUPS, PAD_ID)
    else:
        _dl_pad(0 if WARM else num_reqs, dl_pad_rows, dl_seq_ptr, dl_slots_ptr, dl_ld, draft_tokens_ptr,
                draft_tokens_stride, NUM_PASS, NUM_GROUPS, PAD_ID, BLOCK_SIZE)

_DL_NONE = dict(dl_ptrs=None, dl_ints=None, dl_pad_rows=0)

def dl_ok(spec) -> bool:

    v = getattr(spec, "_q36_dl_ok", None)
    if v is not None:
        return v
    from vllm.q36.flags_mtp_tail2 import draft_loop_flag

    if not draft_loop_flag():
        spec._q36_dl_ok = False
        return False
    if getattr(spec, "block_tables", None) is None or getattr(spec, "attn_groups", None) is None:
        return False
    if getattr(spec, "q36_sampler", None) is None:
        return False
    backends = {g.backend.get_name() for gs in spec.attn_groups for g in gs}
    why = None
    if not (begin_enabled() and transition_ok(spec)):
        why = "needs VLLM_Q36_MTP_BEGIN + VLLM_Q36_MTP_TRANSITION (fused decode with mtp-tail's advance and meta)"
    elif getattr(spec, "supports_mm_inputs", False):
        why = "multimodal draft inputs"
    elif spec.block_tables.cp_size != 1 or getattr(spec, "dcp_size", 1) != 1:
        why = "context parallelism"
    elif not backends or any(not b.startswith("FLASHINFER") for b in backends):
        why = f"draft attention backends {sorted(backends)}"
    elif _kbt_groups(spec) is None:
        why = "more than one draft attention group with kernel blocks"
    elif spec.num_speculative_steps > spec.draft_tokens.shape[1]:
        why = "draft count above draft_tokens"
    elif getattr(spec.q36_sampler, "tp4_ws", None) is not None and not getattr(spec.q36_sampler, "tp4_ex", False):

        why = "TP4 vocab-parallel sampler without VLLM_Q36_TP4_DRAFT_EX"
    spec._q36_dl_ok = why is None
    if why is None and not torch.cuda.is_current_stream_capturing():
        dl_args(spec)
    from vllm.logger import init_logger

    init_logger(__name__).info("q36 w3-draft-loop: draft passes in place %s%s", "on" if why is None else "off",
                               "" if why is None else f" ({why})")
    return spec._q36_dl_ok

def _kbt_groups(spec):

    gs = [g for groups in spec.attn_groups for g in groups if getattr(g, "kernel_block_size", None) is not None]
    return gs if len(gs) <= 1 else None

def dl_bufs(spec) -> dict:

    b = getattr(spec, "_q36_dl", None)
    if b is not None:
        return b
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID as PAD

    k = int(spec.draft_tokens.shape[1])
    R = int(spec.max_num_reqs)
    bt = spec.block_tables
    dev = spec.draft_tokens.device

    cap = torch.cuda.is_current_stream_capturing()
    mk = (lambda shape, dt, v: torch.empty(shape, dtype=dt, device=dev)) if cap else (
        lambda shape, dt, v: torch.full(shape, v, dtype=dt, device=dev))
    b = dict(
        k=k,
        R=R,
        pos=mk((k, R), torch.int64, 0),
        seq=mk((k, R), torch.int32, 0),
        key=mk((k, R), torch.int64, 0),
        slots=mk((max(k - 1, 1), bt.num_kv_cache_groups, R), bt.slot_mappings.dtype, PAD),
        steps=spec._q36_dl_steps,
    )
    spec._q36_dl = b
    return b

def dl_args(spec) -> dict:

    a = getattr(spec, "_q36_dl_args", None)
    if a is not None:
        return a
    b = dl_bufs(spec)
    kg = _kbt_groups(spec) or []
    a = dict(b=b, kbt=None, kbt_cols=0)
    if kg:
        g = kg[0]
        in_bt = spec.block_tables.input_block_tables[g.kv_cache_group_id]
        bpk = g.kv_cache_spec.block_size // g.kernel_block_size
        kbt = g.kernel_block_table[0]
        a.update(kbt=kbt, kbt_off=g.kernel_block_offsets, kbt_mul=int(getattr(g, "kernel_block_stride", None) or bpk),
                 in_bt=in_bt, kbt_cols=int(in_bt.shape[1]), bpk=int(bpk))
        assert kbt.shape[1] >= in_bt.shape[1] * bpk and kbt.stride(1) == 1 and in_bt.stride(1) == 1

    bt = spec.block_tables
    kb = a["kbt"]
    ptrs = [b["pos"], b["seq"], b["key"], b["slots"], spec.max_model_len_gpu, bt.block_table_ptrs,
            bt.block_table_strides, bt.block_sizes_tensor, bt.slot_mapping_enabled, spec.draft_tokens,
            kb if kb is not None else b["pos"], a["kbt_off"] if kb is not None else b["pos"],
            a["in_bt"] if kb is not None else b["pos"]]
    ints = [b["R"], spec.draft_tokens.stride(0), kb.stride(0) if kb is not None else 0, a.get("kbt_mul", 0),
            a["in_bt"].stride(0) if kb is not None else 0, a["kbt_cols"]]
    for t in ptrs:
        assert t.data_ptr() % 16 == 0, "q36 w3-draft-loop: packed buffers must be 16-byte aligned"
    a["keep"] = ptrs
    dev = spec.draft_tokens.device
    if torch.cuda.is_current_stream_capturing():
        hp = torch.tensor([t.data_ptr() for t in ptrs], dtype=torch.uint64).pin_memory()
        hi = torch.tensor(ints, dtype=torch.int64).pin_memory()
        a["keep_host"] = (hp, hi)
        a["ptrs"], a["ints"] = hp.to(dev, non_blocking=True), hi.to(dev, non_blocking=True)
    else:
        a["ptrs"] = torch.tensor([t.data_ptr() for t in ptrs], dtype=torch.uint64, device=dev)
        a["ints"] = torch.tensor(ints, dtype=torch.int64, device=dev)
    spec._q36_dl_args = a
    return a

def _dl_kernel_args(spec, a: dict, pad_rows: int) -> dict:
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID as PAD

    b = a["b"]
    bt = spec.block_tables
    kbt = a["kbt"]
    return dict(
        dl_ptrs=a["ptrs"], dl_ints=a["ints"], dl_pad_rows=min(pad_rows, b["R"]),
        DL=True, NUM_PASS=b["k"] - 1, NUM_PASS_P2=triton.next_power_of_2(max(b["k"] - 1, 1)),
        NUM_GROUPS=bt.num_kv_cache_groups, K_DRAFTS=b["k"], KBT=kbt is not None,
        BPK=a.get("bpk", 1), PAD_ID=PAD,
    )

def dl_meta(spec, input_batch, num_rejected: torch.Tensor, num_reqs: int, warm: bool = False) -> None:

    from vllm.v1.attention.backends.utils import PAD_SLOT_ID as PAD

    b = dl_bufs(spec)
    bt = spec.block_tables
    ib = spec.input_buffers
    n = 0 if warm else num_reqs
    _dl_meta_kernel[(n + 1,)](
        spec.sample_src_positions,
        input_batch.seq_lens if not warm else ib.seq_lens,
        num_rejected if not warm else ib.seq_lens,
        spec.idx_mapping,
        b["pos"], b["seq"], b["key"], b["slots"], b["R"], b["R"],
        spec.max_model_len_gpu,
        bt.block_table_ptrs, bt.block_table_strides, bt.block_sizes_tensor, bt.slot_mapping_enabled,
        spec.draft_tokens, spec.draft_tokens.stride(0),
        n,
        WARM=warm, NUM_PASS=b["k"] - 1, NUM_PASS_P2=triton.next_power_of_2(max(b["k"] - 1, 1)),
        NUM_GROUPS=bt.num_kv_cache_groups, K_DRAFTS=b["k"], PAD_ID=PAD,
        BLOCK_SIZE=1024,
    )

def _remap(md, swaps: dict, memo: dict):

    import dataclasses

    key = id(md)
    if key in memo:
        return memo[key]
    if not dataclasses.is_dataclass(md) or isinstance(md, type):
        return md
    changes = {}
    for f in dataclasses.fields(md):
        v = getattr(md, f.name, None)
        if isinstance(v, torch.Tensor):
            if v.dim() == 1:
                for base, new in swaps.items():
                    if v.data_ptr() == base[0] and v.numel() <= new.numel() and v.dtype == new.dtype:
                        changes[f.name] = new[: v.numel()]
                        break
                    if base[0] <= v.data_ptr() < base[0] + base[1]:
                        raise RuntimeError(f"q36 w3-draft-loop: attention metadata field {f.name} views a per-pass "
                                           "buffer at an offset; set VLLM_Q36_MTP_DRAFT_LOOP=0")
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            nv = _remap(v, swaps, memo)
            if nv is not v:
                changes[f.name] = nv
    out = dataclasses.replace(md, **changes) if changes else md
    memo[key] = out
    return out

def dl_pass(spec, attn_metadata: dict | None, step: int, num_tokens: int):

    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

    b = dl_bufs(spec)
    ib = spec.input_buffers
    md = None
    if attn_metadata is not None:
        swaps = {(ib.seq_lens.data_ptr(), ib.seq_lens.numel() * ib.seq_lens.element_size()): b["seq"][step],
                 (ib.positions.data_ptr(), ib.positions.numel() * ib.positions.element_size()): b["pos"][step]}
        memo: dict = {}
        md = {name: _remap(m, swaps, memo) for name, m in attn_metadata.items()}
    sm = build_slot_mappings_by_layer(b["slots"][step - 1], spec.kv_cache_config)
    ids = spec.draft_tokens[:num_tokens, step - 1]
    return md, sm, ids, b["pos"][step][:num_tokens], b["key"][step], b["steps"][step]

def dl_decode_rows(spec, num_reqs: int, is_profile: bool = False) -> int | None:

    if getattr(spec, "dp_size", 1) != 1:
        return None
    from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

    desc, _ = dispatch_cg_and_sync_dp(
        spec.decode_cudagraph_manager, num_reqs, num_reqs, uniform_token_count=1, dp_size=1, dp_rank=0,
        need_eager=is_profile, parallel_config=spec.vllm_config.parallel_config,
    )
    spec._q36_dl_desc = ((num_reqs, is_profile), desc)
    return int(desc.num_reqs or desc.num_tokens or num_reqs)

def dl_first_rider(spec, src: torch.Tensor, rows: int):

    if not dl_ok(spec):
        return None
    dst = spec.hidden_states
    if (
        src.dim() != 2
        or src.dtype != torch.bfloat16
        or dst.dtype != torch.bfloat16
        or src.shape[1] != dst.shape[1]
        or src.shape[1] % 8
        or src.stride(1) != 1
        or dst.stride(1) != 1
        or src.stride(0) % 8
        or dst.stride(0) % 8
        or src.data_ptr() % 16
        or dst.data_ptr() % 16
        or src.shape[0] < rows
        or dst.shape[0] < rows
    ):
        return None
    return (src, dst, None)
