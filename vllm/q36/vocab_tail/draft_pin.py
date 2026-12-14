# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import functools
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

C7_RUNNERS = ("c7p", "c7n")

@dataclass(frozen=True)
class Entry:
    max_m: int
    runner: str
    tactic: Any

SHIPPED_VR200: tuple[Entry, ...] = (
    Entry(128, "mm", -1),
    Entry(256, "sm107", ((256, 256), (2, 2), False, 256)),
)

MX107_VR200: tuple[Entry, ...] = (
    Entry(32, "mm", -1),
    Entry(64, "c7p", "t128x64_c2x1_s1_i128"),
    Entry(128, "c7p", "t256x128_c2x1_s1_i256"),
    Entry(240, "c7p", "t256x256_c2x2_s0_i256"),
    Entry(256, "c7p", "t256x192_c2x2_s0_i256"),
)

def parse_table(spec: str) -> tuple[Entry, ...]:

    out = []
    for item in filter(None, (s.strip() for s in spec.split(";"))):
        mm, _, rest = item.partition("=")
        runner, _, tac = rest.partition(":")
        runner, tac = runner.strip(), tac.strip()
        out.append(Entry(int(mm), runner, tac if runner in C7_RUNNERS else ast.literal_eval(tac)))
    out.sort(key=lambda e: e.max_m)
    return tuple(out)

@functools.cache
def _runner(label: str):
    from flashinfer.gemm import gemm_base as gb

    if label in C7_RUNNERS:
        return None
    if label == "sm107":
        return gb._cute_dsl_gemm_mxfp8_sm107_runner(torch.bfloat16)
    if label == "low_m":
        return gb._cute_dsl_gemm_mxfp8_runner(10, 7, True, torch.bfloat16, low_m_only=True)
    if label == "cutlass":
        major, _ = torch.cuda.get_device_capability()
        return gb.get_cutlass_mxfp8_gemm_module(major).cutlass_mxfp8_gemm_runner()
    raise ValueError(f"unknown mm_mxfp8 runner {label!r} (sm107, low_m, cutlass, c7p, c7n)")

@functools.cache
def _c7(runner: str, cfg: str):

    from vllm.q36.dense_gemm.kernels import CuteSm107, from_name

    c = from_name(f"{runner}:{cfg}")
    if not isinstance(c, CuteSm107) or c.cap:
        raise ValueError(f"draft head pin: {runner}:{cfg} is not an uncapped q36 CuTe DSL SM107 tactic")
    return c

class PinnedMxfp8:

    def __init__(self, table: tuple[Entry, ...], device: torch.device):
        self.table = table
        self.ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
        for e in table:
            if e.runner in C7_RUNNERS:
                _c7(e.runner, e.tactic).prepare(device)
            elif e.runner != "mm":
                _runner(e.runner)

    def entry(self, m: int) -> Entry | None:

        for e in self.table:
            if m <= e.max_m:
                return None if e.runner == "mm" else e
        return None

    def __call__(self, a_q: torch.Tensor, w_t: torch.Tensor, a_sf: torch.Tensor, w_sf: torch.Tensor) -> torch.Tensor:
        e = self.entry(a_q.shape[0])
        assert e is not None
        out = torch.empty((a_q.shape[0], w_t.shape[1]), dtype=torch.bfloat16, device=a_q.device)
        if e.runner in C7_RUNNERS:
            _c7(e.runner, e.tactic).run(a_q, a_sf, w_t, w_sf, out)
            return out
        _runner(e.runner)(inputs=[a_q, w_t, a_sf, w_sf, torch.bfloat16, out, self.ws], tactic=e.tactic)
        return out

def _mx107_on() -> bool:
    from vllm.q36.flags_vocab_tail import DRAFT_HEAD_MX107

    return bool(DRAFT_HEAD_MX107.get())

def make(device: torch.device, spec: str = "") -> PinnedMxfp8 | None:

    table = parse_table(spec) if spec else (MX107_VR200 if _mx107_on() else SHIPPED_VR200)
    if not table:
        logger.warning("q36 draft head pin (VLLM_Q36_DRAFT_HEAD_PIN): no table for this device; mm_mxfp8 kept")
        return None
    logger.info("q36 MXFP8 draft head pinned: %s",
                "; ".join(f"<= {e.max_m}: {e.runner} {e.tactic}" for e in table))
    return PinnedMxfp8(table, device)
