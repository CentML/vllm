# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36.launch_graph.pdl import pdl_trigger, pdl_wait
from vllm.triton_utils import tl, triton

@functools.cache
def _epi_pdl() -> bool:
    from vllm.q36 import flags_w3_verify_tail as F
    from vllm.q36.launch_graph.pdl import triton_launch_pdl

    return F.on("epi") and triton_launch_pdl()

@triton.jit
def _post_update_vec_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    draft_tokens_ptr,
    draft_tokens_out_ptr,
    num_draft_tokens,
    output_bin_mask_ptr,
    output_bin_mask_stride,
    BLOCK: tl.constexpr,
):
    req_id = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    if req_state_idx < 0:
        return
    off = tl.arange(0, BLOCK)
    if draft_tokens_ptr is not None:
        dm = off < num_draft_tokens
        d = tl.load(draft_tokens_ptr + req_id * num_draft_tokens + off, mask=dm)
        tl.store(draft_tokens_out_ptr + req_state_idx * num_draft_tokens + off, d, mask=dm)

    total_len = tl.load(total_len_ptr + req_state_idx)
    num_sampled = tl.load(num_sampled_ptr + req_id)
    sm = off < num_sampled
    toks = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + off, mask=sm, other=0)
    if num_sampled > 0:
        last = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1)
        tl.store(last_sampled_tokens_ptr + req_state_idx, last)
        tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
    tl.store(all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + off, toks, mask=sm)
    if output_bin_counts_ptr is not None:
        tl.atomic_add(output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + toks,
                      tl.full([BLOCK], 1, tl.int32), mask=sm)
    if output_bin_mask_ptr is not None:
        tl.atomic_or(output_bin_mask_ptr + req_state_idx * output_bin_mask_stride + toks // 32,
                     (1 << (toks % 32)).to(tl.int32), mask=sm)

    if query_start_loc_ptr is None:
        query_len = 0
    else:
        query_start = tl.load(query_start_loc_ptr + req_id)
        query_end = tl.load(query_start_loc_ptr + req_id + 1)
        query_len = query_end - query_start
    num_rejected = tl.load(num_rejected_ptr + req_id)
    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)

@triton.jit
def _post_update_vec_pdl_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    draft_tokens_ptr,
    draft_tokens_out_ptr,
    num_draft_tokens,
    output_bin_mask_ptr,
    output_bin_mask_stride,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):

    pdl_wait(launch_pdl)
    pdl_trigger(launch_pdl)
    req_id = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    if req_state_idx < 0:
        return
    off = tl.arange(0, BLOCK)
    if draft_tokens_ptr is not None:
        dm = off < num_draft_tokens
        d = tl.load(draft_tokens_ptr + req_id * num_draft_tokens + off, mask=dm)
        tl.store(draft_tokens_out_ptr + req_state_idx * num_draft_tokens + off, d, mask=dm)

    total_len = tl.load(total_len_ptr + req_state_idx)
    num_sampled = tl.load(num_sampled_ptr + req_id)
    sm = off < num_sampled
    toks = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + off, mask=sm, other=0)
    if num_sampled > 0:
        last = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1)
        tl.store(last_sampled_tokens_ptr + req_state_idx, last)
        tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
    tl.store(all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + off, toks, mask=sm)
    if output_bin_counts_ptr is not None:
        tl.atomic_add(output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + toks,
                      tl.full([BLOCK], 1, tl.int32), mask=sm)
    if output_bin_mask_ptr is not None:
        tl.atomic_or(output_bin_mask_ptr + req_state_idx * output_bin_mask_stride + toks // 32,
                     (1 << (toks % 32)).to(tl.int32), mask=sm)

    if query_start_loc_ptr is None:
        query_len = 0
    else:
        query_start = tl.load(query_start_loc_ptr + req_id)
        query_end = tl.load(query_start_loc_ptr + req_id + 1)
        query_len = query_end - query_start
    num_rejected = tl.load(num_rejected_ptr + req_id)
    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)

def post_update_vec(idx_mapping, num_computed_tokens, last_sampled_tokens, output_bin_counts, sampled_tokens,
                    num_sampled, num_rejected, query_start_loc, all_token_ids, total_len, draft_tokens,
                    draft_tokens_out, output_bin_mask) -> bool:

    if output_bin_counts is not None and output_bin_counts.dtype != torch.int32:
        return False

    from vllm.q36.mtp_tail2 import setup as _r5_setup

    if _r5_setup.enabled():
        args = dict(idx_mapping=idx_mapping, num_computed_tokens=num_computed_tokens,
                    last_sampled_tokens=last_sampled_tokens, output_bin_counts=output_bin_counts,
                    sampled_tokens=sampled_tokens, num_sampled=num_sampled, num_rejected=num_rejected,
                    query_start_loc=query_start_loc, all_token_ids=all_token_ids, total_len=total_len,
                    draft_tokens=draft_tokens, draft_tokens_out=draft_tokens_out, output_bin_mask=output_bin_mask)
        if _r5_setup.arm_post_update(args, lambda: _launch(**args)):
            return True
    _launch(idx_mapping, num_computed_tokens, last_sampled_tokens, output_bin_counts, sampled_tokens, num_sampled,
            num_rejected, query_start_loc, all_token_ids, total_len, draft_tokens, draft_tokens_out, output_bin_mask)
    return True

def _launch(idx_mapping, num_computed_tokens, last_sampled_tokens, output_bin_counts, sampled_tokens, num_sampled,
            num_rejected, query_start_loc, all_token_ids, total_len, draft_tokens, draft_tokens_out,
            output_bin_mask) -> None:
    num_reqs = idx_mapping.shape[0]
    width = max(sampled_tokens.shape[1], draft_tokens.shape[1] if draft_tokens is not None else 1)
    pdl = {"launch_pdl": True} if _epi_pdl() else {}
    kernel = _post_update_vec_pdl_kernel if pdl else _post_update_vec_kernel
    kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        sampled_tokens,
        sampled_tokens.stride(0),
        num_sampled,
        num_rejected,
        query_start_loc,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        draft_tokens,
        draft_tokens_out,
        draft_tokens.shape[1] if draft_tokens is not None else 0,
        output_bin_mask,
        output_bin_mask.stride(0) if output_bin_mask is not None else 0,
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
        **pdl,
    )
