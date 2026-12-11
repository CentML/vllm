# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.q36.flags_bf16_gemm import ROUTER as BF16_ROUTER
from vllm.q36.moe_gemm import ops

NUM_EXPERTS = 256
HIDDEN = 2048
ROUTE_MAX_T = 32
ROUTE_NORM_MAX_T = 16
FUSED_MAX_T = 768
HIST_INTS = 1 + 32 * 9
FOLD_DOMAIN = 260

def heuristic_tile(t: int, top_k: int, num_experts: int) -> int:

    avg = t * top_k / num_experts
    tile = 8
    while tile < avg and tile < 256:
        tile *= 2
    return tile

def max_ctas(t: int, top_k: int, num_experts: int, tile: int) -> int:

    rem = t * top_k
    filled = min(num_experts, rem)
    return filled + (rem - filled) // tile

@dataclass
class RouteBuffers:

    t: int
    top_k: int
    tile: int
    fold: bool
    xq: torch.Tensor
    xsf: torch.Tensor
    expw: torch.Tensor
    exp2perm: torch.Tensor
    perm2tok: torch.Tensor
    cta_batch: torch.Tensor
    cta_limit: torch.Tensor
    total_padded: torch.Tensor
    non_exiting: torch.Tensor
    packed: torch.Tensor
    histogram: torch.Tensor
    tokens_per_expert: torch.Tensor
    tile_hist: torch.Tensor
    _slots: dict | None = None

    @property
    def entries(self) -> int:
        return self.top_k + (1 if self.fold else 0)

    @property
    def domain(self) -> int:
        return FOLD_DOMAIN if self.fold else NUM_EXPERTS

    @classmethod
    def allocate(cls, t: int, top_k: int, tile: int, fold: bool, device, share: RouteBuffers | None = None
                 ) -> RouteBuffers:

        k = top_k + (1 if fold else 0)
        dom = FOLD_DOMAIN if fold else NUM_EXPERTS
        ctas = max_ctas(t, k, dom, tile) + (t + tile - 1) // tile + 1
        i32 = dict(dtype=torch.int32, device=device)
        if share is not None:
            assert share.t == t and share.top_k == top_k and share.fold == fold
            return cls(
                t=t, top_k=top_k, tile=tile, fold=fold, xq=share.xq, xsf=share.xsf, expw=share.expw,
                exp2perm=share.exp2perm, perm2tok=torch.empty(ctas * tile + 1, **i32),
                cta_batch=torch.empty(ctas, **i32), cta_limit=torch.empty(ctas, **i32),
                total_padded=share.total_padded, non_exiting=share.non_exiting, packed=share.packed,
                histogram=share.histogram, tokens_per_expert=share.tokens_per_expert, tile_hist=share.tile_hist,
            )
        return cls(
            t=t, top_k=top_k, tile=tile, fold=fold,
            xq=torch.empty((t, HIDDEN), dtype=torch.float8_e4m3fn, device=device),
            xsf=torch.empty(t * HIDDEN // 32, dtype=torch.uint8, device=device),
            expw=torch.empty((t, k), dtype=torch.bfloat16, device=device),
            exp2perm=torch.empty(t * k, **i32),
            perm2tok=torch.empty(ctas * tile + 1, **i32),
            cta_batch=torch.empty(ctas, **i32),
            cta_limit=torch.empty(ctas, **i32),
            total_padded=torch.zeros(1, **i32),
            non_exiting=torch.zeros(1, **i32),
            packed=torch.empty((t, k), **i32),
            histogram=torch.zeros(max(2 * dom, 512), **i32),
            tokens_per_expert=torch.zeros(dom, **i32),
            tile_hist=torch.empty(256 * NUM_EXPERTS // 2, **i32),
        )

    def slot(self, t: int | None = None):

        t = self.t if t is None else t
        if self._slots is None:
            self._slots = {}
        s = self._slots.get(t)
        if s is None:
            from flashinfer.fused_moe import TrtllmMoERoutingMetadataSlot

            s = TrtllmMoERoutingMetadataSlot(
                self.tile, self.total_padded, self.exp2perm, self.perm2tok, self.expw[:t], self.histogram,
                self.tokens_per_expert, self.cta_batch, self.cta_limit, self.non_exiting)
            self._slots[t] = s
        return s

    def xsf_fi(self, t: int | None = None) -> torch.Tensor:

        t = self.t if t is None else t
        return self.xsf[: t * (HIDDEN // 32)].view(torch.float8_e4m3fn)

def _outs(b: RouteBuffers):
    return (b.xq.view(torch.uint8), b.xsf, b.expw, b.exp2perm, b.perm2tok, b.cta_batch, b.cta_limit,
            b.total_padded, b.non_exiting)

def router_route(b: RouteBuffers, x, gate, top_k: int, tile: int, fold: bool, hist=None, pdl: bool = False):
    torch.ops.q36_ops.moe_router_route(x, gate, *_outs(b), b.packed, hist, top_k, tile, fold, pdl)

def router_route_norm(b: RouteBuffers, x, residual, h, nw, eps: float, gate, top_k: int, tile: int, fold: bool,
                      hist=None, pdl: bool = False):
    torch.ops.q36_ops.moe_router_route_norm(x, residual, h, nw, float(eps), gate, *_outs(b), b.packed, hist, top_k,
                                            tile, fold, pdl)

def router_permute(b: RouteBuffers, x, gate, top_k: int, tile: int, fold: bool, pdl: bool = False):
    torch.ops.q36_ops.moe_router_permute(x, gate, *_outs(b), b.packed, b.tile_hist, top_k, tile, fold, pdl)

def route_logits(b: RouteBuffers, logits, x, top_k: int, tile: int, fold: bool, pdl: bool = False):
    torch.ops.q36_ops.moe_route_logits(logits, x, *_outs(b), b.packed, b.tile_hist, top_k, tile, fold, pdl)

def route(b: RouteBuffers, x, gate, top_k: int, fold: bool, hist=None, logits_fn=None, pdl: bool = False) -> str:

    t = x.shape[0]
    if t <= ROUTE_MAX_T and x.shape[1] == HIDDEN:
        router_route(b, x, gate, top_k, b.tile, fold, hist=hist, pdl=pdl)
        return "router_route"
    if t <= FUSED_MAX_T:
        router_permute(b, x, gate, top_k, b.tile, fold, pdl=pdl)
        return "router_permute"

    if logits_fn is None and BF16_ROUTER:
        from vllm.q36.bf16_gemm.gemm import router_logits

        logits_fn = lambda v: router_logits(v, gate)  # noqa: E731
    logits = logits_fn(x) if logits_fn is not None else torch.mm(x, gate.t())
    route_logits(b, logits, x, top_k, b.tile, fold, pdl=pdl)
    return "route_logits"

assert ops
