# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

HKV, HQ, GROUP = 2, 16, 8
PREFILL_SPLIT_COST = (0.0, 1.0, 1.123, 1.151, 1.184, 1.235, 1.273, 1.315, 1.355)
GEN_ROWS_PER_CTA = 128
PARTIAL_BYTES_PER_ROW = 4 * 256 + 8
COUNTER_SLOTS = 1 << 16

@dataclass(frozen=True)
class GenPrefill:
    sm_count: int

def select_prefill_fmha(q_lens: list[int], kv_lens: list[int], scratch: int, sms: int) -> int:

    n = len(q_lens)
    if n == 0 or (n == 1 and kv_lens[0] - q_lens[0] < 8 * q_lens[0]):
        return 0
    tpc = GEN_ROWS_PER_CTA // GROUP
    sgt = mgt = sct = mkv = 0
    gkw = ckw = 0.0
    for q, k in zip(q_lens, kv_lens):
        gt, ct = -(-q // tpc), -(-q // GEN_ROWS_PER_CTA)
        sgt += gt
        mgt = max(mgt, gt)
        sct += ct
        gkw += gt * k
        ckw += ct * k
        mkv = max(mkv, k)
    gen_ctas = sgt * HKV
    gen_kv, ctx_kv = gkw / sgt, ckw / sct
    grid = mgt * HKV * n
    max_ctas = min(scratch // (GEN_ROWS_PER_CTA * PARTIAL_BYTES_PER_ROW), COUNTER_SLOTS)
    max_splits = min(len(PREFILL_SPLIT_COST) - 1, max(1, mkv // 8192), max_ctas // max(grid, 1))
    best = max(-(-(sct * HQ) // sms) * ctx_kv, mkv)
    bs = 0
    for s in range(1, max_splits + 1):
        c = PREFILL_SPLIT_COST[s] * max(-(-(s * gen_ctas) // sms) * gen_kv / s, mkv / s)
        if c < best:
            best, bs = c, s
    return bs * grid if bs else 0
