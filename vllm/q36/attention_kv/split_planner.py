# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

DECODE_MAX_KV_PER_CTA = 16384
DECODE_MAX_OVER_MEAN_KV = 4
DECODE_MIN_SPLITS = 2

_PARTIAL_STATS_BYTES = 8

COUNTER_SLOTS = 16384

WORKSPACE_HEADER_BYTES = 4 << 20

def cdiv(a: int, b: int) -> int:
    return -(-a // b)

def gen_tile_q(max_q_len: int, group: int) -> int:

    rows = max_q_len * group
    tile = 8
    while tile < rows and tile < 128:
        tile *= 2
    return tile

@dataclass(frozen=True)
class SplitPlan:
    splits: int
    grid: int
    sm_count: int
    capped: bool

def splits_1kv(max_kv_len: int) -> int:

    if max_kv_len <= 8192 + 1024:
        return 48
    if max_kv_len <= 16384 + 1024:
        return 16
    return cdiv(max(max_kv_len, 1), 1024)

def decode_splits(
    num_seqs: int,
    max_q_len: int,
    max_kv_len: int,
    kv_skew: int,
    *,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sms: int,
    scratch_bytes: int,
    cap: int = 40,
) -> SplitPlan:

    if num_seqs <= 0 or max_q_len <= 0 or num_kv_heads <= 0 or sms <= 0:
        return SplitPlan(1, 0, sms, False)
    max_q_len = min(max_q_len, 16)
    group = max(1, num_qo_heads // num_kv_heads)
    tile = gen_tile_q(max_q_len, group)
    bytes_per_cta = tile * (4 * head_dim + _PARTIAL_STATS_BYTES)
    max_ctas = min(max(scratch_bytes, 0) // bytes_per_cta, COUNTER_SLOTS)
    grid = cdiv(max_q_len * group, tile) * num_kv_heads * num_seqs
    wave = sms // grid
    capped = cap > 0 and wave > cap and num_kv_heads > 1
    if capped:
        wave = cap
    latency = max(cdiv(max(max_kv_len, 1), DECODE_MAX_KV_PER_CTA), wave)
    if num_kv_heads == 1:
        s1 = splits_1kv(max_kv_len)
        if latency > s1:
            latency = s1
            capped = True
    skew = max(kv_skew, DECODE_MAX_OVER_MEAN_KV)
    bandwidth = max(cdiv(skew * sms, grid), DECODE_MIN_SPLITS)
    splits = min(latency, bandwidth, max_ctas // grid)
    if splits < 2:
        splits = 1
    return SplitPlan(splits, grid, splits * grid, capped)

def kv_skew(lengths) -> int:

    n = s = m = 0
    for x in lengths:
        n += 1
        s += int(x)
        m = max(m, int(x))
    return 0 if s <= 0 else cdiv(m * n, s)

def kv_skew_tensor(lengths) -> int:

    a = lengths.numpy() if hasattr(lengths, "numpy") else lengths
    if a.size == 0:
        return 0
    s = int(a.sum(dtype="int64"))
    return 0 if s <= 0 else cdiv(int(a.max()) * int(a.size), s)

def skew_matters(
    num_seqs: int, max_q_len: int, max_kv_len: int, *, num_qo_heads: int, num_kv_heads: int, sms: int, cap: int = 40
) -> bool:

    if num_seqs <= 0 or max_q_len <= 0 or num_kv_heads <= 0 or sms <= 0:
        return False
    q = min(max_q_len, 16)
    group = max(1, num_qo_heads // num_kv_heads)
    grid = cdiv(q * group, gen_tile_q(q, group)) * num_kv_heads * num_seqs
    wave = sms // grid
    if cap > 0:
        wave = min(wave, cap)
    latency = max(cdiv(max(max_kv_len, 1), DECODE_MAX_KV_PER_CTA), wave)
    return max(cdiv(DECODE_MAX_OVER_MEAN_KV * sms, grid), DECODE_MIN_SPLITS) < latency

