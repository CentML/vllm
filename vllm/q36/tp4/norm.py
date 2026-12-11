# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.q36.tp4 import comm, runtime as tp4_rt

HIDDEN = 2048

@dataclass
class Q36PushedOut:

    m: int
    device: torch.device

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.m, HIDDEN))

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

@dataclass
class Q36Fc2PushOut:

    fp8: bool
    g1: torch.Tensor
    g1_sf: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    exp2perm: torch.Tensor
    expw: torch.Tensor
    cta_batch: torch.Tensor
    non_exiting: torch.Tensor
    x: torch.Tensor
    w_gate: torch.Tensor
    m: int
    top_k: int
    max_tiles: int
    act_sf_layout: int

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.m, HIDDEN))

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def device(self) -> torch.device:
        return self.x.device

def _alloc_mxfp8(m: int, k: int, sf_layout: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.q36.moe_gemm import ops as mops

    return mops.empty_mxfp8(m, k, device, layout=sf_layout)

def _select_channel(ctx: comm.TP4CommContext, m: int) -> comm.Channel:
    if m >= tp4_rt.bulk_min_t() and m <= ctx.bulk.max_rows:
        return ctx.bulk
    return ctx.hidden

def norm_fused_tp4(norm: Any, x: Any, residual: torch.Tensor | None, linear: Any, write_y: bool):

    from vllm.q36.moe_gemm import dense as mg_dense
    from vllm.q36.moe_gemm.moe import Q36MoeOut, mxfp8_activation, pdl, takes_mxfp8

    ctx = comm.get_comm()
    quant = takes_mxfp8(linear)
    m = x.m if isinstance(x, (Q36PushedOut, Q36Fc2PushOut, Q36MoeOut)) else x.shape[0]
    dev = x.device
    sf_layout = mg_dense.act_sf_layout(linear, m) if quant else comm.SF_LINEAR
    need_y = write_y or not quant
    y = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev) if need_y else None
    q, sf = _alloc_mxfp8(m, HIDDEN, sf_layout, dev) if quant else (None, None)
    q_u8 = q.view(torch.uint8) if q is not None else None
    sf_u8 = sf.reshape(-1) if sf is not None else None
    use_pdl = pdl()

    if isinstance(x, Q36PushedOut):
        assert quant and q is not None and sf is not None and q_u8 is not None and sf_u8 is not None
        comm.ar_pushed_add_rmsnorm_quant(
            ctx.hidden, q_u8, sf_u8, y, residual, norm.weight, norm.variance_epsilon, m, sf_layout, use_pdl)
        return mxfp8_activation(q, sf, m, HIDDEN), y, residual

    if isinstance(x, Q36Fc2PushOut):
        comm.moe_fc2_push(
            ctx.hidden, x.fp8, x.g1, x.g1_sf, x.w2, x.w2_sf, x.exp2perm, x.expw, x.cta_batch, x.non_exiting,
            x.x, x.w_gate, residual, y, q_u8, sf_u8, norm.weight, norm.variance_epsilon,
            m, x.top_k, x.max_tiles, x.act_sf_layout, sf_layout, use_pdl)
        return (mxfp8_activation(q, sf, m, HIDDEN) if quant else None), y, residual

    if isinstance(x, Q36MoeOut):
        ch = _select_channel(ctx, m)
        comm.ar_moe_combine_norm(
            ch, q_u8, sf_u8, y, residual, x.fc2, x.exp2perm, x.expw, x.shared, x.x, x.w_gate,
            norm.weight, norm.variance_epsilon, m, x.top_k, sf_layout, use_pdl)
        return (mxfp8_activation(q, sf, m, HIDDEN) if quant else None), y, residual

    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.shape[-1] != HIDDEN:
        return None
    if quant:
        assert q is not None and sf is not None and q_u8 is not None and sf_u8 is not None
        ch = _select_channel(ctx, m)
        comm.ar_add_rmsnorm_quant(
            ch, q_u8, sf_u8, y, residual, x.contiguous(), norm.weight, norm.variance_epsilon, m, sf_layout, use_pdl)
        return mxfp8_activation(q, sf, m, HIDDEN), y, (x if residual is None else residual)

    ch = _select_channel(ctx, m)
    ar_out = torch.empty_like(x)
    if ch.ctas > 0:
        comm.bulk_allreduce_bf16(ch, ar_out, x.contiguous(), pdl=use_pdl)
    else:
        comm.allreduce_bf16(ch, ar_out, x.contiguous(), pdl=use_pdl)
    if residual is None:
        return None, norm(ar_out), ar_out
    y_out, res_out = norm(ar_out, residual)
    return None, y_out, res_out

def norm_plain_tp4(norm: Any, x: Any, residual: torch.Tensor | None):

    from vllm.q36.moe_gemm.moe import Q36MoeOut, pdl

    ctx = comm.get_comm()
    use_pdl = pdl()
    if isinstance(x, Q36Fc2PushOut):
        y = torch.empty((x.m, HIDDEN), dtype=torch.bfloat16, device=x.device)
        comm.moe_fc2_push(
            ctx.hidden, x.fp8, x.g1, x.g1_sf, x.w2, x.w2_sf, x.exp2perm, x.expw, x.cta_batch, x.non_exiting,
            x.x, x.w_gate, residual, y, None, None, norm.weight, norm.variance_epsilon,
            x.m, x.top_k, x.max_tiles, x.act_sf_layout, comm.SF_LINEAR, use_pdl)
        return y, residual

    if isinstance(x, Q36MoeOut):
        ch = _select_channel(ctx, x.m)
        y = torch.empty((x.m, HIDDEN), dtype=torch.bfloat16, device=x.device)
        comm.ar_moe_combine_norm(
            ch, None, None, y, residual, x.fc2, x.exp2perm, x.expw, x.shared, x.x, x.w_gate,
            norm.weight, norm.variance_epsilon, x.m, x.top_k, comm.SF_LINEAR, use_pdl)
        return y, residual

    if isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16 and x.shape[-1] == HIDDEN:
        ch = _select_channel(ctx, x.shape[0])
        ar_out = torch.empty_like(x)
        if ch.ctas > 0:
            comm.bulk_allreduce_bf16(ch, ar_out, x.contiguous(), pdl=use_pdl)
        else:
            comm.allreduce_bf16(ch, ar_out, x.contiguous(), pdl=use_pdl)
        return norm(ar_out, residual) if residual is not None else (norm(ar_out), ar_out)
    return None
