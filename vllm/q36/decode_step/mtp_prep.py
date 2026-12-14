# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.kernels.triton.fused_pre_fc_norms import _gemma_rms_norm
from vllm.triton_utils import tl, triton

@triton.jit
def _embed_pre_fc_norms_kernel(
    ids_ptr,
    ids_stride,
    table_ptr,
    table_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    eps,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
    R5_EARLY: tl.constexpr = False,
):
    if R5_EARLY:

        off = tl.arange(0, BLOCK)
        mask = off < H
        ew = tl.load(emb_w_ptr + off, mask=mask)
        hw = tl.load(hid_w_ptr + off, mask=mask)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        tok = tl.program_id(0)
        tid = tl.load(ids_ptr + tok * ids_stride).to(tl.int64)
        h = tl.load(hidden_ptr + tok * hidden_stride + off, mask=mask, other=0.0)
        e = tl.load(table_ptr + tid * table_stride + off, mask=mask, other=0.0)
        e_normed = _gemma_rms_norm(e, ew, eps, H)
        h_normed = _gemma_rms_norm(h, hw, eps, H)
        tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)
        tl.store(out_ptr + tok * out_stride + H + off, h_normed, mask=mask)
        return
    if PDL:

        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < H

    tid = tl.load(ids_ptr + tok * ids_stride).to(tl.int64)
    e = tl.load(table_ptr + tid * table_stride + off, mask=mask, other=0.0)
    ew = tl.load(emb_w_ptr + off, mask=mask)
    e_normed = _gemma_rms_norm(e, ew, eps, H)
    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)

    h = tl.load(hidden_ptr + tok * hidden_stride + off, mask=mask, other=0.0)
    hw = tl.load(hid_w_ptr + off, mask=mask)
    h_normed = _gemma_rms_norm(h, hw, eps, H)
    tl.store(out_ptr + tok * out_stride + H + off, h_normed, mask=mask)

@triton.jit
def _embed_pre_fc_norms_h_early_kernel(
    ids_ptr,
    ids_stride,
    table_ptr,
    table_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    eps,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):

    tok = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < H
    ew = tl.load(emb_w_ptr + off, mask=mask)
    hw = tl.load(hid_w_ptr + off, mask=mask)
    h = tl.load(hidden_ptr + tok * hidden_stride + off, mask=mask, other=0.0, cache_modifier=".cg")
    h_normed = _gemma_rms_norm(h, hw, eps, H)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    tid = tl.load(ids_ptr + tok * ids_stride).to(tl.int64)
    e = tl.load(table_ptr + tid * table_stride + off, mask=mask, other=0.0)
    e_normed = _gemma_rms_norm(e, ew, eps, H)
    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)
    tl.store(out_ptr + tok * out_stride + H + off, h_normed, mask=mask)

_H_EARLY = [False]

class hidden_early:

    def __init__(self, on: bool):
        self.on = bool(on)
        self.prev = False

    def __enter__(self):
        self.prev = _H_EARLY[0]
        _H_EARLY[0] = self.on
        return self

    def __exit__(self, *exc):
        _H_EARLY[0] = self.prev
        return False

@functools.cache
def h_early_enabled() -> bool:

    from vllm.q36 import flags_r6_mtp as _R6

    if not _R6.R6_MTP_PREP_H_EARLY:
        return False
    kw = _pdl_kw()
    return bool(kw.get("PDL")) and bool(kw.get("R5_EARLY"))

@functools.cache
def _pdl_kw() -> dict:

    from vllm.q36 import flags_moe_gemm as _F
    from vllm.q36.launch_graph.pdl import triton_launch_pdl

    from vllm.q36 import flags_r5_mtp as _R5

    kw = {"PDL": True, "launch_pdl": True} if _F.MTP_PREP_PDL and triton_launch_pdl() else {}
    if _R5.R5_MTP_PREP_EARLY:
        kw["R5_EARLY"] = True
    return kw

_AFTER: list = [None]

def embed_pre_fc_norms(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:

    out = _embed_pre_fc_norms(input_ids, table, hidden_states, emb_weight, hid_weight, eps)
    after = _AFTER[0]
    if after is not None:
        _AFTER[0] = None
        after()
    return out

def _embed_pre_fc_norms(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    n = input_ids.shape[0]
    h = table.shape[1]
    out = torch.empty(n, 2 * h, dtype=table.dtype, device=table.device)
    if n == 0:
        return out
    from vllm.q36 import flags_decode_step as FD

    if (FD.MTP_PREP_CUDA and h % 256 == 0 and h // 8 <= 1024 and input_ids.is_cuda
            and input_ids.dtype in (torch.int32, torch.int64) and table.dtype == torch.bfloat16
            and hidden_states.dtype == torch.bfloat16 and emb_weight.dtype == torch.bfloat16
            and hid_weight.dtype == torch.bfloat16 and table.stride(0) % 8 == 0 and hidden_states.stride(0) % 8 == 0):
        from vllm.q36 import flags_moe_gemm as FM
        from vllm.q36.moe_gemm import ops as mops

        if mops.ensure():
            ids = input_ids.contiguous() if not input_ids.is_contiguous() else input_ids
            return mops.mtp_prep(out, table, ids, hidden_states, emb_weight, hid_weight, eps, pdl=bool(FM.PDL))
    if _H_EARLY[0] and h_early_enabled():
        _embed_pre_fc_norms_h_early_kernel[(n,)](
            input_ids,
            input_ids.stride(0),
            table,
            table.stride(0),
            hidden_states,
            hidden_states.stride(0),
            emb_weight,
            hid_weight,
            eps,
            out,
            out.stride(0),
            h,
            triton.next_power_of_2(h),
            PDL=True,
            launch_pdl=True,
        )
        return out
    _embed_pre_fc_norms_kernel[(n,)](
        input_ids,
        input_ids.stride(0),
        table,
        table.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        eps,
        out,
        out.stride(0),
        h,
        triton.next_power_of_2(h),
        **_pdl_kw(),
    )
    return out

def usable(embed_tokens) -> bool:

    if getattr(embed_tokens, "_q36_replicated_weight", None) is not None:
        return True
    if getattr(embed_tokens, "tp_size", 1) == 4:
        from vllm.q36.tp4 import runtime as tp4_rt

        if tp4_rt.moe_enabled() and not torch.cuda.is_current_stream_capturing():
            if tp4_rt.replicate_embedding(embed_tokens) is not None:
                return True
    qm = getattr(embed_tokens, "quant_method", None)
    w = getattr(embed_tokens, "weight", None)
    return (
        type(qm).__name__ == "UnquantizedEmbeddingMethod"
        and getattr(embed_tokens, "tp_size", 1) == 1
        and isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.stride(-1) == 1
    )
