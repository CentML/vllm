# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

@triton.jit(do_not_specialize=["n", "last_row"])
def _kv4_first_rows_kernel(lti_ptr, pos_ptr, seq_ptr, rows_ptr, kv_ptr, n, last_row, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    idx = tl.load(lti_ptr + i, mask=m, other=0)
    sl = tl.load(seq_ptr + i, mask=m, other=0)
    valid = sl > 0
    p = tl.load(pos_ptr + idx, mask=m, other=0)
    tl.store(rows_ptr + i, tl.where(valid, idx, last_row).to(tl.int32), mask=m)
    tl.store(kv_ptr + i, tl.where(valid, p + 1, 0).to(tl.int32), mask=m)

def kv4_first_rows(
    last_token_indices: torch.Tensor, positions: torch.Tensor, seq_lens: torch.Tensor, n: int, last_row: int
) -> tuple[torch.Tensor, torch.Tensor]:

    rows = torch.empty(n, dtype=torch.int32, device=seq_lens.device)
    kv = torch.empty(n, dtype=torch.int32, device=seq_lens.device)
    block = 256
    _kv4_first_rows_kernel[(triton.cdiv(n, block),)](
        last_token_indices, positions, seq_lens, rows, kv, n, last_row, BLOCK=block
    )
    return rows, kv
