# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.q36.gdn_prefill import ops as O
from vllm.q36.gdn_prefill import select as S

HV, HK, D = 32, 16, 128
CP_POOL_SLOTS = 16

def _view(ws: torch.Tensor, off: int, numel: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    return ws[off : off + nbytes].view(dtype).view(shape)

class Q36GdnPrefill:

    def __init__(self, device: torch.device, use_fi: bool = True, force: S.Tactic | None = None,
                 allow_cp: bool = True, tp4: bool = False):
        self.tp4 = bool(tp4)
        self.hk = 4 if self.tp4 else HK
        self.hv = 8 if self.tp4 else HV
        O.ensure_ops(self.tp4)
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.fi = None
        self.tm_bytes = 0
        if use_fi:
            from vllm.q36.gdn_prefill import fi

            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            self.fi = fi.get(dev_idx, hk=self.hk, hv=self.hv)
            self.tm_bytes = self.fi.ws_bytes
        self.force = force
        self.allow_cp = allow_cp
        self._ws: torch.Tensor | None = None
        self.stats: dict[str, int] = {}

        self.live_exit = False

    def workspace(self, nbytes: int) -> torch.Tensor:
        if self._ws is None or self._ws.numel() < nbytes:
            self._ws = torch.empty(max(nbytes, 1 << 20), dtype=torch.uint8, device=self.device)
        return self._ws

    def workspace_bytes(self, max_seqs: int, max_rows: int) -> int:

        many = O.layout(max_seqs, max_rows, self.tm_bytes, 0, self.tp4)[O.L_TOTAL]
        few = O.layout(min(max_seqs, S.FI_MAX_SEQS), max_rows, self.tm_bytes, 0, self.tp4)[O.L_TOTAL]
        return max(many, few)

    def select(self, num_seqs: int, num_rows: int, concurrent_rows: int | None) -> S.Tactic:
        return S.select(num_seqs, num_rows, concurrent_rows, self.sms, self.fi is not None, self.force, self.allow_cp,
                        hv=self.hv)

    def run(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        out: torch.Tensor,
        params: torch.Tensor,
        ssm: torch.Tensor,
        conv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        ckpt_start: torch.Tensor | None,
        ckpt_dst: torch.Tensor | None,
        num_seqs: int,
        row0: int,
        num_rows: int,
        *,
        concurrent_rows: int | None = None,
        conv_done: torch.cuda.Event | None = None,
        tactic: S.Tactic | None = None,
        workspace: torch.Tensor | None = None,
        ck_ssm: torch.Tensor | None = None,
        ck_conv: torch.Tensor | None = None,
        row_lo: torch.Tensor | None = None,
        n_live: torch.Tensor | None = None,
        mx: tuple | None = None,
    ) -> S.Tactic | None:

        stream = torch.cuda.current_stream()
        if num_seqs <= 0 or num_rows <= 0:
            if conv_done is not None:
                conv_done.record(stream)
            return None
        t = tactic if tactic is not None else self.select(num_seqs, num_rows, concurrent_rows)
        cp_m = t.num_segments if t.kind == S.CONTEXT_PARALLEL else 0
        lay = O.layout(num_seqs, num_rows, self.tm_bytes, cp_m, self.tp4)
        ws = workspace if workspace is not None else self.workspace(lay[O.L_TOTAL])
        launch = torch.ops.q36_ops.tp4_gdn_pf_launch if self.tp4 else torch.ops.q36_ops.gdn_pf_launch

        def L(stage: int) -> None:
            launch(
                stage, qkvz, ba, out, params, ssm, conv, ck_ssm, ck_conv, cu_seqlens, positions, slots, ckpt_start,
                ckpt_dst, ws, num_seqs, row0, num_rows, t.kind, cp_m, self.tm_bytes, row_lo,
            )

        L(O.STAGE_CONV)
        if conv_done is not None:
            conv_done.record(stream)
        if t.kind == S.CHUNKED:
            L(O.STAGE_CHUNK)
        else:
            self._flashinfer(t, lay, ws, ssm, ck_ssm if ck_ssm is not None else ssm, ckpt_start is not None, num_seqs,
                             stream, L, n_live)
        if mx is None:
            L(O.STAGE_NORM)
        else:
            launch(
                O.STAGE_NORM, qkvz, ba, out, params, ssm, conv, ck_ssm, ck_conv, cu_seqlens, positions, slots,
                ckpt_start, ckpt_dst, ws, num_seqs, row0, num_rows, t.kind, cp_m, self.tm_bytes, row_lo,
                mx[0].view(torch.uint8), mx[1], mx[2], mx[3] if len(mx) > 3 else -1,
            )
        k = t.name()
        self.stats[k] = self.stats.get(k, 0) + 1
        return t

    def _flashinfer(
        self, t: S.Tactic, lay: tuple[int, ...], ws: torch.Tensor, ssm: torch.Tensor, ck_pool: torch.Tensor,
        has_ck: bool, n: int, stream: torch.cuda.Stream, L: Any, n_live: torch.Tensor | None = None,
    ) -> None:
        from vllm.q36.gdn_prefill.fi import NO_CKPT_EVERY

        assert self.fi is not None
        rp = lay[O.L_ROWS_PADDED]
        f32, bf = torch.float32, torch.bfloat16
        hk, hv = self.hk, self.hv
        q = _view(ws, lay[O.L_WQ], rp * hk * D, bf, (rp, hk, D))
        k = _view(ws, lay[O.L_WK], rp * hk * D, bf, (rp, hk, D))
        v = _view(ws, lay[O.L_WV], rp * hv * D, bf, (rp, hv, D))
        alpha = _view(ws, lay[O.L_WA], rp * hv, f32, (rp, hv))
        beta = _view(ws, lay[O.L_WB], rp * hv, f32, (rp, hv))
        o = _view(ws, lay[O.L_OWS], rp * hv * D, bf, (rp, hv, D))
        tm = _view(ws, lay[O.L_FI_TM], self.tm_bytes, torch.int8, (self.tm_bytes,))
        ck_every = S.CKPT_EVERY if has_ck else NO_CKPT_EVERY
        i32 = torch.int32
        if t.kind == S.FLASHINFER:
            bounds = _view(ws, lay[O.L_BOUNDS], 2 * n, i32, (2 * n,))
            sidx = _view(ws, lay[O.L_SIDX], 2 * n, i32, (2 * n,))
            ck = _view(ws, lay[O.L_FM], lay[O.L_CK_LEN], i32, (lay[O.L_CK_LEN],))
            if t.v_split == 0:

                assert n_live is not None and n_live.numel() >= 2
                for vs in (1, 2):
                    self.fi.launch(vs, q, k, v, alpha, beta, o, bounds, ssm, ssm, sidx, ck_pool, ck, ck_every, tm,
                                   stream, n_live[vs - 1 : vs])
                return
            self.fi.launch(t.v_split, q, k, v, alpha, beta, o, bounds, ssm, ssm, sidx, ck_pool, ck, ck_every, tm,
                           stream, n_live, live_exit=self.live_exit and n_live is not None)
            return
        m = t.num_segments
        na, nc = 1 + 2 * (m - 2), m - 1
        pool = _view(ws, lay[O.L_CP_POOL], CP_POOL_SLOTS * hv * D * D, bf, (CP_POOL_SLOTS, hv, D, D))
        L(O.STAGE_CP_PREP)
        bA = _view(ws, lay[O.L_BA], 2 * na, i32, (2 * na,))
        sA = _view(ws, lay[O.L_SA], 2 * na, i32, (2 * na,))
        ckA = _view(ws, lay[O.L_CKA], lay[O.L_CKA_LEN], i32, (lay[O.L_CKA_LEN],))
        self.fi.launch(t.v_split_a, q, k, v, alpha, beta, o, bA, pool, pool, sA, ck_pool, ckA, ck_every, tm, stream)
        L(O.STAGE_CP_COMBINE)
        bC = _view(ws, lay[O.L_BC], 2 * nc, i32, (2 * nc,))
        sC = _view(ws, lay[O.L_SC], 2 * nc, i32, (2 * nc,))
        ckC = _view(ws, lay[O.L_CKC], lay[O.L_CKC_LEN], i32, (lay[O.L_CKC_LEN],))
        self.fi.launch(t.v_split_c, q, k, v, alpha, beta, o, bC, pool, ssm, sC, ck_pool, ckC, ck_every, tm, stream)

def batch_tables(
    cu: list[int], pos0: list[int], ckpt: list[list[int]] | None, device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:

    n = len(cu) - 1
    positions = torch.zeros(max(rows, cu[-1]), dtype=torch.int32)
    for i in range(n):
        if cu[i + 1] > cu[i]:
            positions[cu[i]] = pos0[i]
    cs = cd = None
    if ckpt is not None:
        start, dst = [], []
        for i in range(n):
            ln = cu[i + 1] - cu[i]
            nb = (pos0[i] + ln) // 128 - pos0[i] // 128 if ln > 0 else 0
            lst = list(ckpt[i]) + [-1] * max(0, nb - len(ckpt[i]))
            start.append(len(dst))
            dst += lst[:nb]
        cs = torch.tensor(start, dtype=torch.int32, device=device)
        cd = torch.tensor(dst + [-1], dtype=torch.int32, device=device)
    return (torch.tensor(cu, dtype=torch.int32, device=device), positions.to(device), cs, cd)
