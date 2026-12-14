# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.q36.tp4 import comm, fc1_only
from vllm.q36.tp4.norm import Q36Fc2PushOut

_WS_CACHE: dict[tuple[int, int, int], fc1_only.Fc1Workspace] = {}

def run_fc1_for_push_ext(
    w: Any,
    rb: Any,
    x_out: torch.Tensor,
    w_gate: torch.Tensor,
    t: int,
    top_k: int,
    pdl: bool,
) -> Q36Fc2PushOut | None:

    if not fc1_only.ensure_fc1() or fc1_only._MOD is None:
        return None
    fp8 = w.quant == "mxfp8"
    ne = int(w.num_experts)
    inter = int(w.inter)
    hidden = int(w.hidden)
    max_tiles = min(t * top_k, ne - 1) + (t + 7) // 8
    if t > 24 or max_tiles > 195 or rb.tile != 8:
        return None
    dev = x_out.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, max_tiles, inter)
    fws = _WS_CACHE.get(key)
    if fws is None:
        fws = fc1_only.Fc1Workspace(max_tiles, inter, dev)
        _WS_CACHE[key] = fws
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    fc1_only._MOD.fc1_run(
        fp8, 8, t, inter, hidden, ne, max_tiles,
        rb.xq[:t].view(torch.uint8), rb.xsf.view(torch.uint8),
        w.w13.view(torch.uint8), w.w13_sf.view(torch.uint8),
        fws.g1, fws.g1_sf,
        rb.perm2tok, rb.total_padded, rb.cta_batch, rb.cta_limit, rb.non_exiting,
        fws.ws, stream_ptr, dev_idx, pdl,
    )
    return Q36Fc2PushOut(
        fp8=fp8, g1=fws.g1, g1_sf=fws.g1_sf, w2=w.w2, w2_sf=w.w2_sf,
        exp2perm=rb.exp2perm, expw=rb.expw, cta_batch=rb.cta_batch, non_exiting=rb.non_exiting,
        x=x_out, w_gate=w_gate, m=t, top_k=top_k, max_tiles=max_tiles, act_sf_layout=comm.SF_LINEAR,
    )
