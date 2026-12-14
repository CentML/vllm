# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

AREA = "gdn-prefill"

L_TOTAL, L_WQ, L_WK, L_WV, L_WG, L_WB, L_WA, L_CT, L_CA, L_CGC, L_CBETA = range(11)
L_FM, L_OMAP, L_BOUNDS, L_SIDX, L_OWS, L_FI_TM, L_CP_POOL, L_BA, L_SA, L_CKA, L_BC, L_SC, L_CKC = range(11, 24)
L_FI, L_ROWS_PADDED, L_CK_LEN, L_CKA_LEN, L_CKC_LEN = range(24, 29)

STAGE_CONV, STAGE_CHUNK, STAGE_CP_PREP, STAGE_CP_COMBINE, STAGE_NORM = range(5)

@functools.cache
def ensure_ops(tp4: bool = False) -> None:

    if tp4:
        from vllm.q36.tp4.sampler import ensure_tp4_ops

        ensure_tp4_ops(required=True)
        return
    load_ops([AREA, "gdn"])
    for name in ("gdn_pf_launch", "gdn_pf_stage"):
        try:
            torch.library.register_fake(f"q36_ops::{name}")(lambda *a, **k: None)
        except RuntimeError:
            pass

def available(tp4: bool = False) -> bool:
    ensure_ops(tp4)
    return hasattr(torch.ops.q36_ops, "tp4_gdn_pf_launch" if tp4 else "gdn_pf_launch")

@functools.lru_cache(maxsize=4096)
def layout(num_seqs: int, num_rows: int, fi_tm_bytes: int, cp_m: int, tp4: bool = False) -> tuple[int, ...]:
    ensure_ops(tp4)
    fn = torch.ops.q36_ops.tp4_gdn_pf_layout if tp4 else torch.ops.q36_ops.gdn_pf_layout
    return tuple(fn(num_seqs, num_rows, fi_tm_bytes, cp_m))
