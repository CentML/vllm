# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.q36.launch_graph.pdl import pdl_trigger, pdl_wait, triton_launch_pdl
from vllm.triton_utils import tl, triton

_PRE_BLOCK = 1024
_REQ_BLOCK = 128

@triton.jit(do_not_specialize=["num_logits", "n", "num_state_rows", "num_bonus"])
def _verify_pre_kernel(

    draft_sampled_ptr,
    pos_ptr,
    input_ids_ptr,
    positions_ptr,
    logits_indices_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    prefill_len_ptr,
    num_logits,

    draft_tokens_ptr,
    draft_tokens_stride0,
    draft_tokens_stride1,
    idx_mapping_ptr,
    cu_num_logits_ptr,
    num_drafted_ptr,
    num_verified_ptr,
    idx32_ptr,
    n,
    num_state_rows,
    num_bonus,
    G1,
    K: tl.constexpr,
    COUNTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    REQ_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < G1:
        block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = block < num_logits
        token_idx = tl.load(logits_indices_ptr + block, mask=mask)
        token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
        pos = tl.load(positions_ptr + token_idx, mask=mask)
        req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
        local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
        prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)
        is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
        token_id = tl.where(is_placeholder, -1, token_id)
        tl.store(draft_sampled_ptr + block, token_id, mask=mask)
        tl.store(pos_ptr + block, pos, mask=mask)
    else:
        rows = (pid - G1) * REQ_BLOCK + tl.arange(0, REQ_BLOCK)
        m = rows < n
        idx = tl.load(idx_mapping_ptr + rows, mask=m, other=0)
        tl.store(idx32_ptr + rows, idx.to(tl.int32), mask=m)
        if COUNTS:
            idx = idx.to(tl.int64)
            idx = tl.where(idx < 0, idx + num_state_rows, idx)
            cnt = tl.zeros([REQ_BLOCK], dtype=tl.int64)
            for j in tl.static_range(K):
                tok = tl.load(draft_tokens_ptr + idx * draft_tokens_stride0 + j * draft_tokens_stride1, mask=m,
                              other=-1)
                cnt += (tok != -1).to(tl.int64)
            c0 = tl.load(cu_num_logits_ptr + rows, mask=m, other=0)
            c1 = tl.load(cu_num_logits_ptr + rows + 1, mask=m, other=0)
            num_in_forward = (c1 - c0 - num_bonus).to(tl.int64)
            tl.store(num_drafted_ptr + rows, cnt, mask=m)
            tl.store(num_verified_ptr + rows, tl.minimum(num_in_forward, cnt), mask=m)

def verify_pre(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    draft_tokens: torch.Tensor | None,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus: int,
    num_drafted: torch.Tensor,
    num_verified: torch.Tensor,
    idx32: torch.Tensor,
) -> None:

    num_logits = logits_indices.shape[0]
    n = idx_mapping.shape[0]
    g1 = triton.cdiv(num_logits, _PRE_BLOCK)
    g2 = triton.cdiv(n, _REQ_BLOCK)
    counts = draft_tokens is not None
    dt = draft_tokens if counts else idx32
    _verify_pre_kernel[(g1 + g2,)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_logits,
        dt,
        dt.stride(0) if counts else 0,
        dt.stride(1) if counts else 0,
        idx_mapping,
        cu_num_logits,
        num_drafted,
        num_verified,
        idx32,
        n,
        dt.shape[0] if counts else 0,
        int(num_bonus),
        g1,
        K=draft_tokens.shape[1] if counts else 1,
        COUNTS=counts,
        BLOCK_SIZE=_PRE_BLOCK,
        REQ_BLOCK=_REQ_BLOCK,
    )

@triton.jit
def _first_gather_body(
    rows_ptr,
    pos_ptr,
    seq_lens_ptr,
    q8_ptr,
    q8_stride,
    qkv_ptr,
    qkv_stride,
    res_ptr,
    res_stride,
    q8c_ptr,
    qkvc_ptr,
    resc_ptr,
    kv_lens_ptr,
    n,
    nl,
    W_Q: tl.constexpr,
    W_QKV: tl.constexpr,
    W_RES: tl.constexpr,
    RES: tl.constexpr,
    BLOCK: tl.constexpr,
):

    i = tl.program_id(0)
    part = tl.program_id(1)
    r = tl.load(rows_ptr + i).to(tl.int64)
    if part == 0:
        if i < n:
            sl = tl.load(seq_lens_ptr + i)
            p = tl.load(pos_ptr + r)
            tl.store(kv_lens_ptr + i, tl.where(sl > 0, p + 1, 0).to(tl.int32))
            for c in range(0, W_Q, BLOCK):
                o = c + tl.arange(0, BLOCK)
                mk = o < W_Q
                tl.store(q8c_ptr + i * W_Q + o, tl.load(q8_ptr + r * q8_stride + o, mask=mk), mask=mk)
    elif part == 1:
        if i < nl:
            for c in range(0, W_QKV, BLOCK):
                o = c + tl.arange(0, BLOCK)
                mk = o < W_QKV
                tl.store(qkvc_ptr + i * W_QKV + o, tl.load(qkv_ptr + r * qkv_stride + o, mask=mk), mask=mk)
    elif RES:
        if i < nl:
            for c in range(0, W_RES, BLOCK):
                o = c + tl.arange(0, BLOCK)
                mk = o < W_RES
                tl.store(resc_ptr + i * W_RES + o, tl.load(res_ptr + r * res_stride + o, mask=mk), mask=mk)

@triton.jit(do_not_specialize=["n", "nl"])
def _first_gather_kernel(rows_ptr, pos_ptr, seq_lens_ptr, q8_ptr, q8_stride, qkv_ptr, qkv_stride, res_ptr, res_stride,
                         q8c_ptr, qkvc_ptr, resc_ptr, kv_lens_ptr, n, nl, W_Q: tl.constexpr, W_QKV: tl.constexpr,
                         W_RES: tl.constexpr, RES: tl.constexpr, BLOCK: tl.constexpr):
    _first_gather_body(rows_ptr, pos_ptr, seq_lens_ptr, q8_ptr, q8_stride, qkv_ptr, qkv_stride, res_ptr, res_stride,
                       q8c_ptr, qkvc_ptr, resc_ptr, kv_lens_ptr, n, nl, W_Q, W_QKV, W_RES, RES, BLOCK)

@triton.jit(do_not_specialize=["n", "nl"])
def _first_gather_pdl_kernel(rows_ptr, pos_ptr, seq_lens_ptr, q8_ptr, q8_stride, qkv_ptr, qkv_stride, res_ptr,
                             res_stride, q8c_ptr, qkvc_ptr, resc_ptr, kv_lens_ptr, n, nl, W_Q: tl.constexpr,
                             W_QKV: tl.constexpr, W_RES: tl.constexpr, RES: tl.constexpr, BLOCK: tl.constexpr,
                             launch_pdl: tl.constexpr):

    pdl_wait(launch_pdl)
    pdl_trigger(launch_pdl)
    _first_gather_body(rows_ptr, pos_ptr, seq_lens_ptr, q8_ptr, q8_stride, qkv_ptr, qkv_stride, res_ptr, res_stride,
                       q8c_ptr, qkvc_ptr, resc_ptr, kv_lens_ptr, n, nl, W_Q, W_QKV, W_RES, RES, BLOCK)

def first_gather(
    rows: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    q8: torch.Tensor,
    qkv: torch.Tensor,
    res: torch.Tensor | None,
    n: int,
    nl: int,
    pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:

    dev = q8.device
    q8_2 = q8.reshape(q8.shape[0], -1)
    q8c = torch.empty((n,) + tuple(q8.shape[1:]), dtype=q8.dtype, device=dev)
    qkvc = torch.empty((nl, qkv.shape[1]), dtype=qkv.dtype, device=dev)
    resc = torch.empty((nl, res.shape[1]), dtype=res.dtype, device=dev) if res is not None else None
    kv_lens = torch.empty(n, dtype=torch.int32, device=dev)
    if n == 0:
        return q8c, qkvc, resc, kv_lens
    wq8, wqkv = _int32_view(q8_2), _int32_view(qkv)
    wres = _int32_view(res) if res is not None else None
    pdl = triton_launch_pdl() if pdl is None else bool(pdl)
    kernel, extra = (_first_gather_pdl_kernel, {"launch_pdl": True}) if pdl else (_first_gather_kernel, {})
    kernel[(n, 3 if res is not None else 2)](
        rows,
        positions,
        seq_lens,
        wq8,
        wq8.stride(0),
        wqkv,
        wqkv.stride(0),
        wres if wres is not None else kv_lens,
        wres.stride(0) if wres is not None else 0,
        _int32_view(q8c.reshape(n, -1)),
        _int32_view(qkvc),
        _int32_view(resc) if resc is not None else kv_lens,
        kv_lens,
        n,
        nl,
        W_Q=wq8.shape[1],
        W_QKV=wqkv.shape[1],
        W_RES=wres.shape[1] if wres is not None else 1,
        RES=res is not None,
        BLOCK=1024,
        **extra,
    )
    return q8c, qkvc, resc, kv_lens

def _int32_view(t: torch.Tensor) -> torch.Tensor:

    assert t.dim() == 2 and t.stride(1) == 1
    return t.view(torch.uint8).view(torch.int32)
