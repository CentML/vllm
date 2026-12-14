# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections import defaultdict

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

EVERY = int(os.environ.get("Q36_KF4_TIME", "0") or 0)
_pending: list[tuple[torch.cuda.Event, torch.cuda.Event, tuple]] = []
_done: dict[tuple, list[float]] = defaultdict(list)
_n = 0
_host: dict[str, list[float]] = defaultdict(list)

def host(kind: str, us: float) -> None:

    _host[kind].append(us)

def _bucket(x: int, edges: tuple[int, ...]) -> str:
    for e in edges:
        if x <= e:
            return f"<={e}"
    return f">{edges[-1]}"

def begin() -> torch.cuda.Event:
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e

def end(e0: torch.cuda.Event, kind: str, num_tokens: int, max_kv: int) -> None:
    global _n
    if torch.cuda.is_current_stream_capturing():
        return
    e1 = torch.cuda.Event(enable_timing=True)
    e1.record()
    key = (kind, _bucket(num_tokens, (64, 256, 1024, 4096, 16384)), _bucket(max_kv, (4096, 8192, 16384, 40000, 80000)))
    _pending.append((e0, e1, key))
    _n += 1
    keep = []
    for a, b, k in _pending:
        if b.query():
            _done[k].append(a.elapsed_time(b) * 1e3)
        else:
            keep.append((a, b, k))
    _pending[:] = keep
    if EVERY and _n % EVERY == 0:
        parts = []
        for k in sorted(_done):
            v = sorted(_done[k])
            n = len(v)
            parts.append(f"{k[0]} q{k[1]} kv{k[2]}: n {n} p10 {v[n // 10]:.1f} p50 {v[n // 2]:.1f} "
                         f"p90 {v[min(n - 1, 9 * n // 10)]:.1f} us")
        for k in sorted(_host):
            v = sorted(_host[k])
            n = len(v)
            parts.append(f"host {k}: n {n} p50 {v[n // 2]:.1f} p90 {v[min(n - 1, 9 * n // 10)]:.1f} max {v[-1]:.1f} us")
        logger.info("tp4 prefill attention GPU time (%d calls): %s", _n, " | ".join(parts))
