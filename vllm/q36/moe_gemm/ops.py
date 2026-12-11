# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

AREA = "moe-gemm"

@functools.cache
def ensure() -> bool:

    loaded = load_ops([AREA])
    if "moe_gemm" not in loaded:
        return False
    _register_fakes()
    return True

def _register_fakes() -> None:
    lib = "q36_ops::"
    for name in ("gemm_mxskinny", "gemm_skinny_bf16", "gemm_act_quant", "gemm_add_rmsnorm_quant",
                 "gemm_embed_rmsnorm_quant", "gemm_mtp_prep", "moe_combine", "moe_router_topk", "moe_router_route",
                 "moe_router_route_norm", "moe_router_permute", "moe_route_logits",
                 "moe_prefetch_hist", "gemm_prefetch_l2", "moe_mxfp4_quantize", "gemm_sf_relayout"):
        try:
            torch.library.register_fake(lib + name)(lambda *a, **k: None)
        except RuntimeError:
            pass

@functools.cache
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count

def _q():
    return torch.ops.q36_ops

SF_LINEAR, SF_R8C4, SF_R128C4 = 0, 1, 2

def r128_sf_bytes(m: int, k: int) -> int:

    return (m + 127) // 128 * 128 * ((k // 32 + 3) // 4 * 4)

def r8c4_sf_bytes(m: int, k: int) -> int:

    return (m + 7) // 8 * 8 * ((k // 32 + 3) // 4 * 4)

def sf_bytes(layout: int, m: int, k: int) -> int:
    if layout == SF_R8C4:
        return r8c4_sf_bytes(m, k)
    if layout == SF_R128C4:
        return r128_sf_bytes(m, k)
    return m * (k // 32)

def sf_layout_of(sf: torch.Tensor, m: int, k: int) -> int:

    return SF_R8C4 if sf.numel() < r128_sf_bytes(m, k) else SF_R128C4

def empty_mxfp8(m: int, k: int, device, r128: bool = True, layout: int | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:

    if layout is None:
        layout = SF_R128C4 if r128 else SF_LINEAR
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty(sf_bytes(layout, m, k), dtype=torch.uint8, device=device)
    return q, sf

def producer_layout(m: int, consumer=None) -> int:

    from vllm.q36.moe_gemm import dense

    return dense.act_sf_layout(consumer, m)

def sf_relayout(sf: torch.Tensor, m: int, k: int, src: int, dst: int, pdl: bool = False) -> torch.Tensor:

    out = torch.empty(sf_bytes(dst, m, k), dtype=torch.uint8, device=sf.device)
    _q().gemm_sf_relayout(out, sf, m, k, src, dst, pdl)
    return out

def mxskinny_tactics(m: int, n: int, k: int, device_index: int) -> list[int]:
    return list(_q().gemm_mxskinny_tactics(m, n, k, sm_count(device_index)))

def mxskinny_ctas(tactic: int, n: int) -> int:
    return int(_q().gemm_mxskinny_ctas(tactic, n))

def mxskinny(y: torch.Tensor, xq: torch.Tensor, xsf: torch.Tensor, wq: torch.Tensor, wsf: torch.Tensor, m: int,
             tactic: int, pdl: bool, sf_layout: int | None = None) -> torch.Tensor:

    if sf_layout is None:
        sf_layout = sf_layout_of(xsf, m, xq.shape[-1])
    if sf_layout == SF_R128C4:
        _q().gemm_mxskinny(y, xq.view(torch.uint8), xsf, wq.view(torch.uint8), wsf.view(torch.uint8), m, tactic, pdl)
    else:
        _q().gemm_mxskinny(y, xq.view(torch.uint8), xsf, wq.view(torch.uint8), wsf.view(torch.uint8), m, tactic, pdl,
                           sf_layout)
    return y

def skinny_bf16_supported(m: int, n: int, k: int) -> bool:
    return bool(_q().gemm_skinny_bf16_supported(m, n, k))

def skinny_bf16(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor, pdl: bool) -> torch.Tensor:
    _q().gemm_skinny_bf16(y, x, w, pdl)
    return y

SRC_BF16, SRC_SILU_MUL, SRC_ATTN_GATE = 0, 1, 2

def act_quant(x: torch.Tensor, k: int, src: int = SRC_BF16, gate: torch.Tensor | None = None, hd: int = 0,
              r128: bool = True, pdl: bool = False, out=None, layout: int | None = None):

    m = x.shape[0]
    q, sf = out if out is not None else empty_mxfp8(m, k, x.device, r128, layout)
    if layout is None:
        _q().gemm_act_quant(q.view(torch.uint8), sf, x, gate, src, m, k, x.stride(0),
                            gate.stride(0) if gate is not None else 0, hd, r128, pdl)
    else:
        _q().gemm_act_quant(q.view(torch.uint8), sf, x, gate, src, m, k, x.stride(0),
                            gate.stride(0) if gate is not None else 0, hd, r128, pdl, layout)
    return q, sf

def add_rmsnorm_quant(x: torch.Tensor, residual: torch.Tensor | None, w: torch.Tensor, eps: float,
                      write_y: bool, r128: bool = True, pdl: bool = False, layout: int | None = None, consumer=None):

    m, k = x.shape
    if layout is None and r128:
        layout = producer_layout(m, consumer)
    q, sf = empty_mxfp8(m, k, x.device, r128, layout)
    y = torch.empty_like(x) if write_y else None
    if layout is None or (r128 and layout == SF_R128C4):
        _q().gemm_add_rmsnorm_quant(q.view(torch.uint8), sf, y, residual, x, w, eps, m, r128, pdl)
    else:
        _q().gemm_add_rmsnorm_quant(q.view(torch.uint8), sf, y, residual, x, w, eps, m, r128, pdl, layout)
    return q, sf, y

def embed_rmsnorm_quant(table: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, eps: float,
                        write_y: bool, r128: bool = True, pdl: bool = False, layout: int | None = None,
                        consumer=None):

    m = ids.shape[0]
    k = table.shape[1]
    if layout is None and r128:
        layout = producer_layout(m, consumer)
    q, sf = empty_mxfp8(m, k, table.device, r128, layout)
    residual = torch.empty((m, k), dtype=table.dtype, device=table.device)
    y = torch.empty((m, k), dtype=table.dtype, device=table.device) if write_y else None
    if layout is None or (r128 and layout == SF_R128C4):
        _q().gemm_embed_rmsnorm_quant(q.view(torch.uint8), sf, y, residual, table, ids, w, eps, m, r128, pdl)
    else:
        _q().gemm_embed_rmsnorm_quant(q.view(torch.uint8), sf, y, residual, table, ids, w, eps, m, r128, pdl, layout)
    return q, sf, y, residual

def mtp_prep(out: torch.Tensor, table: torch.Tensor, ids: torch.Tensor, h: torch.Tensor, w_emb: torch.Tensor,
             w_hid: torch.Tensor, eps: float, pdl: bool = False) -> torch.Tensor:

    _q().gemm_mtp_prep(out, table, ids, h, w_emb, w_hid, float(eps), ids.shape[0], pdl)
    return out

def combine(fc2, exp2perm, expw, shared, x, w_gate, residual, w_norm, eps, m, top_k, *, write_y: bool,
            quant_k: int | None, r128: bool = True, pdl: bool = False, layout: int | None = None, consumer=None):

    q = sf = None
    if quant_k is not None:
        if layout is None and r128:
            layout = producer_layout(m, consumer)
        q, sf = empty_mxfp8(m, quant_k, x.device, r128, layout)
    y = torch.empty((m, x.shape[1]), dtype=x.dtype, device=x.device) if write_y else None
    if layout is None or (r128 and layout == SF_R128C4):
        _q().moe_combine(None if q is None else q.view(torch.uint8), sf, y, residual, fc2, exp2perm, expw, shared, x,
                         w_gate, w_norm, eps, m, top_k, r128, pdl)
    else:
        _q().moe_combine(None if q is None else q.view(torch.uint8), sf, y, residual, fc2, exp2perm, expw, shared, x,
                         w_gate, w_norm, eps, m, top_k, r128, pdl, layout)
    return q, sf, y

def router_topk(x: torch.Tensor, gate: torch.Tensor, top_k: int = 8, tactic: int = -1, logits: bool = False,
                quant: bool = False, pdl: bool = False):
    t, h = x.shape
    packed = torch.empty((t, top_k), dtype=torch.int32, device=x.device)
    lg = torch.empty((t, gate.shape[0]), dtype=torch.bfloat16, device=x.device) if logits else None
    xq = torch.empty((t, h), dtype=torch.uint8, device=x.device) if quant else None
    xsf = torch.empty((t, h // 32), dtype=torch.uint8, device=x.device) if quant else None
    _q().moe_router_topk(packed, lg, xq, xsf, x, gate, top_k, tactic, pdl)
    return packed, lg, xq, xsf

def prefetch_hist(hist, w13, w13_sf, num_tokens, top_k, num_experts) -> None:
    _q().moe_prefetch_hist(hist, w13, w13_sf, num_tokens, top_k, num_experts)

def prefetch_l2(regions: list[torch.Tensor]) -> None:
    _q().gemm_prefetch_l2(regions)

def mxfp4_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k = x.shape[-1]
    q = torch.empty((*x.shape[:-1], k // 2), dtype=torch.uint8, device=x.device)
    sf = torch.empty((*x.shape[:-1], k // 32), dtype=torch.uint8, device=x.device)
    _q().moe_mxfp4_quantize(q, sf, x.contiguous())
    return q, sf
