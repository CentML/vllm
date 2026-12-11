# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

AREA = "mixed-step"

@functools.cache
def ensure_ops() -> None:

    load_ops([AREA])
    try:
        torch.library.register_fake("q36_ops::mixed_gdn_export_conv")(lambda *a, **k: None)
    except RuntimeError:
        pass

def export_conv(conv_state: torch.Tensor, x: torch.Tensor, cu_seqlens: torch.Tensor, offsets: torch.Tensor,
                blocks: torch.Tensor, null_block: int, state_len: int) -> None:

    ensure_ops()
    torch.ops.q36_ops.mixed_gdn_export_conv(conv_state, x, cu_seqlens, offsets, blocks, null_block, state_len)

from vllm.triton_utils import tl, triton  # noqa: E402

@triton.jit
def _drafted_verified_kernel(
    draft_ptr,
    draft_stride,
    num_slots,
    idx_ptr,
    cu_ptr,
    num_bonus,
    drafted_ptr,
    verified_ptr,
    K: tl.constexpr,
    KP: tl.constexpr,
):
    r = tl.program_id(0)
    slot = tl.load(idx_ptr + r)
    slot = tl.where(slot < 0, slot + num_slots, slot)
    k = tl.arange(0, KP)
    d = tl.load(draft_ptr + slot * draft_stride + k, mask=k < K, other=-1)
    nd = tl.sum((d != -1).to(tl.int64), axis=0)
    nf = (tl.load(cu_ptr + r + 1) - tl.load(cu_ptr + r) - num_bonus).to(tl.int64)
    tl.store(drafted_ptr + r, nd)
    tl.store(verified_ptr + r, tl.minimum(nf, nd))

def drafted_and_verified(
    draft_tokens: torch.Tensor, idx_mapping: torch.Tensor, cu_num_logits: torch.Tensor, num_bonus: int
) -> tuple[torch.Tensor, torch.Tensor]:

    n = idx_mapping.shape[0]
    drafted = torch.empty(n, dtype=torch.int64, device=draft_tokens.device)
    verified = torch.empty(n, dtype=torch.int64, device=draft_tokens.device)
    if n == 0:
        return drafted, verified
    K = draft_tokens.shape[1]
    _drafted_verified_kernel[(n,)](
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.shape[0],
        idx_mapping,
        cu_num_logits,
        num_bonus,
        drafted,
        verified,
        K=K,
        KP=triton.next_power_of_2(max(K, 1)),
    )
    return drafted, verified
