# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass

CKPT_EVERY = 128
NUM_V_HEADS = 32
FI_MAX_SEQS = 16
FI_MAX_ROWS = 1 << 30
FI_MIN_ROWS = 192
FI_MIN_ROWS_PER_SEQ = 64
CP_MIN_SEG = 3
CP_MAX_SEG = 6
CP_FI_SCALE = 1.05
CP_FIXED_US = 6.0
CP_STEP_US = 6.0
CP_FORK_US = 14.0
CP_FORK_US_PER_ROW = 0.06

CHUNKED = 0
FLASHINFER = 1
CONTEXT_PARALLEL = 2

@dataclass(frozen=True)
class Tactic:
    kind: int
    v_split: int = 0
    num_segments: int = 0
    v_split_a: int = 0
    v_split_c: int = 0

    def name(self) -> str:
        if self.kind == CHUNKED:
            return "chunked"
        if self.kind == FLASHINFER:
            return f"fi{self.v_split}"
        return f"cp{self.num_segments}({self.v_split_a},{self.v_split_c})"

def _div_up(a: int, b: int) -> int:
    return -(-a // b)

def fi_makespan(v_split: int, num_seqs: int, length: float, sms: int, hv: int = NUM_V_HEADS) -> float:

    a, b = (11.5, 0.0224) if v_split == 1 else (8.6, 0.0191)
    items = num_seqs * hv * v_split
    return _div_up(items, sms) * (a + b * length)

def fi_makespan_lens(v_split: int, lens: list[int] | tuple[int, ...], sms: int) -> float:

    import numpy as np

    a, b = (11.5, 0.0224) if v_split == 1 else (8.6, 0.0191)
    h = NUM_V_HEADS * v_split
    n = len(lens)
    items = n * h
    if items <= 0:
        return 0.0
    g = min(items, sms)
    cost = a + b * np.repeat(np.asarray(lens, dtype=np.float64), h)
    return float(np.bincount(np.arange(items) % g, weights=cost, minlength=g).max())

def cp_cost(num_segments: int, length: float, sms: int, hv: int = NUM_V_HEADS) -> tuple[float, int, int]:
    seg = length / num_segments
    na, nc = 1 + 2 * (num_segments - 2), num_segments - 1
    a1, a2 = fi_makespan(1, na, seg, sms, hv), fi_makespan(2, na, seg, sms, hv)
    c1, c2 = fi_makespan(1, nc, seg, sms, hv), fi_makespan(2, nc, seg, sms, hv)
    vsa = 2 if a2 <= a1 else 1
    vsc = 2 if c2 <= c1 else 1
    us = CP_FI_SCALE * (min(a1, a2) + min(c1, c2)) + CP_FIXED_US + CP_STEP_US * (num_segments - 2)
    return us, vsa, vsc

def select_prefill(
    num_seqs: int,
    num_rows: int,
    concurrent_rows: int | None,
    force: Tactic | None,
    sms: int,
    allow_cp: bool = True,
    hv: int = NUM_V_HEADS,
) -> Tactic:

    max_segments = min(CP_MAX_SEG, num_rows // CKPT_EVERY)
    forced_segments = force.num_segments if force is not None and force.kind == CONTEXT_PARALLEL else None
    if allow_cp and num_seqs == 1 and (force is None or forced_segments is not None) and max_segments >= CP_MIN_SEG:
        only = forced_segments if forced_segments is not None and CP_MIN_SEG <= forced_segments <= max_segments else None
        length = num_rows + 64.0
        best: tuple[float, int, int, int] | None = None
        for m in range(CP_MIN_SEG, max_segments + 1):
            if only is not None and only != m:
                continue
            us, vsa, vsc = cp_cost(m, length, sms, hv)
            if best is None or us < best[0]:
                best = (us, m, vsa, vsc)
        one = min(fi_makespan(1, 1, length, sms, hv), fi_makespan(2, 1, length, sms, hv))
        fork_us = 0.0 if concurrent_rows is None else CP_FORK_US + CP_FORK_US_PER_ROW * concurrent_rows
        if best is not None and (forced_segments is not None or best[0] + fork_us < one):
            return Tactic(CONTEXT_PARALLEL, num_segments=best[1], v_split_a=best[2], v_split_c=best[3])
    if force is not None and (force.kind == CHUNKED or (force.kind == FLASHINFER and force.v_split in (1, 2))):
        return force
    if force is None and num_rows < max(FI_MIN_ROWS, FI_MIN_ROWS_PER_SEQ * num_seqs):
        return Tactic(CHUNKED)
    length = num_rows / num_seqs
    vs = 2 if fi_makespan(2, num_seqs, length, sms, hv) <= fi_makespan(1, num_seqs, length, sms, hv) else 1
    return Tactic(FLASHINFER, v_split=vs)

def select(
    num_seqs: int,
    num_rows: int,
    concurrent_rows: int | None,
    sms: int,
    fi_available: bool,
    force: Tactic | None = None,
    allow_cp: bool = True,
    hv: int = NUM_V_HEADS,
) -> Tactic:

    if fi_available and num_seqs <= FI_MAX_SEQS and num_rows <= FI_MAX_ROWS:
        return select_prefill(num_seqs, num_rows, concurrent_rows, force, sms, allow_cp, hv)
    return Tactic(CHUNKED)

def parse_force(raw: str) -> Tactic | None:

    v = raw.strip().lower()
    if not v:
        return None
    if v == "chunked":
        return Tactic(CHUNKED)
    if v in ("fi1", "fi2"):
        return Tactic(FLASHINFER, v_split=int(v[2]))
    if v.startswith("cp") and v[2:].isdigit():
        return Tactic(CONTEXT_PARALLEL, num_segments=int(v[2:]))
    raise ValueError(f"not a q36 GDN prefill tactic: {raw!r} (chunked, fi1, fi2, cp3..cp6)")

def _selftest() -> None:
    sms = 212

    def auto(n: int, r: int) -> Tactic:
        return select_prefill(n, r, None, None, sms)

    assert auto(1, 191).kind == CHUNKED and auto(1, 192).kind != CHUNKED
    assert auto(2, 191).kind == CHUNKED
    assert math.isclose(fi_makespan(2, 1, 128, sms), 11.0448)

if __name__ == "__main__":
    _selftest()
    print("ok")
