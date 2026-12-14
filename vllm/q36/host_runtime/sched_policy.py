# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np

from vllm.q36.flags_host_runtime import (
    DECODE_LONGEST_FIRST,
    MAX_RUNNING,
    SCHED_LIMITS,
    PREFILL_INTERVAL,
    PREFILL_INTERVAL_MAX,
    PREFILL_INTERVAL_PEAK,
    PREFILL_INTERVAL_PER_DECODERS,
)

def prefill_interval(decoders: int, per: int, lo: int, hi: int, peak: int) -> int:

    lo = max(lo, 1)
    d = decoders
    if peak:
        d = min(d, max(0, 2 * peak - d))
    if per == 0:
        return lo
    return min(max(1 + d // per, lo), max(hi, lo))

class AdaptivePrefillInterval:

    def __init__(self, per: int = 12, hi: int = 8, peak: int = 80, lo: int = 1):
        self.per, self.hi, self.peak, self.lo = per, hi, peak, lo
        self.steps_since_prefill = 0
        self.deferred_steps = 0
        self.steps = 0

    @classmethod
    def from_flags(cls) -> AdaptivePrefillInterval | None:
        if not PREFILL_INTERVAL:
            return None
        per = int(PREFILL_INTERVAL_PER_DECODERS.get()) or 12
        hi = int(PREFILL_INTERVAL_MAX.get()) or 8
        peak = int(PREFILL_INTERVAL_PEAK.get()) or 80
        return cls(per=per, hi=hi, peak=max(peak, 0))

    def would_defer(self, decoders: int) -> bool:

        return decoders != 0 and self.steps_since_prefill + 1 < prefill_interval(
            decoders, self.per, self.lo, self.hi, self.peak
        )

    def defer(self, decoders: int) -> bool:

        self.steps += 1
        if decoders == 0 or self.steps_since_prefill + 1 >= prefill_interval(
            decoders, self.per, self.lo, self.hi, self.peak
        ):
            self.steps_since_prefill = 0
            return False
        self.steps_since_prefill += 1
        self.deferred_steps += 1
        return True

Q36_MAX_RUNNING = 192
Q36_GEMM_M_LIMIT = 32768

def q36_sched_limits(max_num_seqs: int | None, max_num_batched_tokens: int | None) -> tuple[int, int] | None:

    if not SCHED_LIMITS:
        return None
    if max_num_seqs is None:
        max_num_seqs = int(MAX_RUNNING.get()) or Q36_MAX_RUNNING
    if max_num_batched_tokens is None:
        max_num_batched_tokens = Q36_GEMM_M_LIMIT - max_num_seqs
    return max_num_seqs, max_num_batched_tokens

def decode_order_longest() -> bool:
    return bool(DECODE_LONGEST_FIRST)

def longest_first(
    req_ids: list[str],
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
    kv_len_of: dict[str, int] | None = None,
    kv_len_np: np.ndarray | None = None,
    req_index: dict[str, int] | None = None,
) -> list[str]:

    n = 0
    for r in req_ids:
        if not draft_tokens.get(r) or num_tokens_per_req[r] != decode_query_len:
            break
        n += 1
    if n < 2:
        return req_ids
    head = req_ids[:n]
    if kv_len_of is not None:
        lens = np.fromiter((kv_len_of[r] for r in head), dtype=np.int64, count=n)
    else:
        assert kv_len_np is not None and req_index is not None
        lens = kv_len_np[np.fromiter((req_index[r] for r in head), dtype=np.intp, count=n)]
    order = np.argsort(-lens, kind="stable")
    if (order == np.arange(n)).all():
        return req_ids
    return [head[i] for i in order] + req_ids[n:]
