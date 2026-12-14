# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.q36 import flags_gdn_prefill as FP
from vllm.q36.gdn_prefill import select as S

logger = logging.getLogger(__name__)

NP = S.FI_MAX_SEQS
DUAL = S.Tactic(S.FLASHINFER, v_split=0)
FI2 = S.Tactic(S.FLASHINFER, v_split=2)
FI1 = S.Tactic(S.FLASHINFER, v_split=1)

def form_rule() -> str:

    from vllm.q36 import flags_w3_mixed_gpu as FW

    return FW.GDN_PF_GRAPH_FORM.get()

def enabled() -> bool:
    return bool(FP.GDN_PREFILL_Q36.get()) and bool(FP.GDN_PREFILL_Q36_GRAPH.get())

def single_form() -> bool:

    return bool(FP.GDN_PREFILL_Q36_GRAPH_FI2.get())

def takes_mxfp8() -> bool:

    return enabled() and bool(FP.GDN_PREFILL_Q36_MX.get())

def graph_form(pf: Any, nseq: int, prefill_tokens: int, decode_rows: int, single: bool = False,
               lens: Any = None, rule: str = "") -> int:

    if rule == "span" and lens is not None and len(lens) > 0:
        sms = pf.sms
        if len(lens) * S.NUM_V_HEADS * 2 <= sms:
            return 2
        return 1 if S.fi_makespan_lens(1, lens, sms) < S.fi_makespan_lens(2, lens, sms) else 2
    if single:
        return 2
    t = pf.select(nseq, prefill_tokens, decode_rows if decode_rows > 0 else None)
    if t.kind == S.FLASHINFER and t.v_split in (1, 2):
        return t.v_split
    length = prefill_tokens / max(nseq, 1)
    sms = pf.sms
    return 2 if S.fi_makespan(2, nseq, length, sms) <= S.fi_makespan(1, nseq, length, sms) else 1

class Q36Graph:
    def __init__(self, mg: Any):
        from vllm.q36.gdn_prefill import lean

        self.runner = lean.get(mg.device)
        if self.runner is None or self.runner.pf.fi is None:
            raise ValueError("VLLM_Q36_GDN_PREFILL_Q36_GRAPH needs VLLM_Q36_GDN_PREFILL_Q36 with the FlashInfer forms")
        self.pf = self.runner.pf
        self.device = mg.device
        self.cap = NP + mg.max_tokens // 128 + 1
        self.tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stats = {"steps": 0, "fi1": 0, "fi2": 0, "refused_rows": 0}
        self._compiled = False
        self.single = single_form()

        self.rule = form_rule()
        self.step_form: int | None = None
        if self.rule:
            self.single = False
            self.pf.live_exit = True
        logger.info("q36 GDN prefill graph form: %s", f"per step ({self.rule}): a graph variant per FlashInfer form"
                    if self.rule else "v_split 2 alone" if self.single else "both FlashInfer forms")

    def warm(self, max_tokens: int) -> None:

        if self._compiled:
            return
        self._compiled = True
        if self.rule:
            self.pf.fi.compiled(1, True, True)
            self.pf.fi.compiled(2, True, True)
        else:
            if not self.single:
                self.pf.fi.compiled(1, True)
            self.pf.fi.compiled(2, True)
        self.runner._positions(max_tokens)
        from vllm.q36.gdn_prefill import ops as O

        need = O.layout(NP, max_tokens, self.pf.tm_bytes, 0)[O.L_TOTAL]
        self.pf.workspace(need)

        from vllm.q36.mixed_graphs.gdn import _G_MAX

        for k in range(_G_MAX):
            self.group_tables(k)

    def group_tables(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tables.get(k)
        if t is None:
            t = self.tables[k] = (
                torch.zeros(NP, dtype=torch.int32, device=self.device),
                torch.full((self.cap,), -1, dtype=torch.int32, device=self.device),
            )
        return t

    def tactic(self, nseq: int, prefill_tokens: int, decode_rows: int, lens: Any = None) -> int:

        return graph_form(self.pf, nseq, prefill_tokens, decode_rows, self.single, lens, self.rule)

    def write_host(self, a32: Any, o: dict, nseq: int, prefill_tokens: int, decode_rows: int,
                   pos0: Any | None) -> None:

        p0 = o["q36pos0"]
        if pos0 is not None:
            a32[p0 : p0 + nseq] = pos0
        a32[p0 + nseq : p0 + NP] = 0
        lens = None
        if self.rule == "span" and nseq:
            q0 = o["qsl"]
            lens = a32[q0 + 1 : q0 + nseq + 1] - a32[q0 : q0 + nseq]
            lens = lens + ((pos0[:nseq] % 128) if pos0 is not None else 64)
        vs = self.tactic(nseq, prefill_tokens, decode_rows, lens)
        self.step_form = vs
        lv = o["q36live"]
        a32[lv] = nseq if vs == 1 else 0
        a32[lv + 1] = nseq if vs == 2 else 0
        self.stats["steps"] += 1
        self.stats[f"fi{vs}"] += 1

    def stage(self, mg: Any, nseq: int) -> None:

        qsl = mg.qsl[: NP + 1]
        pos0 = mg.q36pos0
        cu_ck = mg.cu_ck[: NP + 1]
        for gb in mg.groups.values():
            cs, cd = self.group_tables(gb.k)
            torch.ops.q36_ops.gdn_pf_stage(qsl, pos0, self.runner.positions, cu_ck, gb.ck_blocks, 128, cs, cd,
                                           self.runner.lost, NP)

    def capture(self, mg: Any, layer: Any, gb: Any, qkvz: torch.Tensor, ba: torch.Tensor, out2: torch.Tensor,
                mx: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:

        T = qkvz.shape[0]
        cs, cd = self.group_tables(gb.k)
        if self.rule:
            from vllm.q36.mixed_graphs import gdn as _mgg

            v1 = _mgg.variant() == _mgg.FORM_V1
            tactic, n_live = (FI1, mg.q36live[0:1]) if v1 else (FI2, mg.q36live[1:2])
        else:
            tactic = FI2 if self.single else DUAL
            n_live = mg.q36live[1:2] if self.single else mg.q36live
        self.pf.run(
            qkvz, ba, out2, layer._q36_params, layer.kv_cache[1], layer.kv_cache[0], mg.qsl[: NP + 1],
            self.runner.positions, gb.cidx[:NP], cs, cd, NP, 0, T, tactic=tactic,
            conv_done=layer._q36_conv_done, row_lo=mg.row_lo, n_live=n_live,
            mx=None if mx is None else (mx[0], mx[1], T),
        )
