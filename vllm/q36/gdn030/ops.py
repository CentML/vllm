# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from vllm.q36 import load_ops

HK, HV, D = 16, 32, 128
CONV_DIM = 8192
HIDDEN = 2048
BA_DIM = 64
MAX_Q = 6
PEND_HEAD_BYTES = 5440
PEND_BYTES = HV * PEND_HEAD_BYTES
PARAM_BYTES = 4 * CONV_DIM * 2 + HV * 4 * 2 + D * 4

PERSISTENT, SMALL, MID, MID3 = 0, 1, 2, 3
FAMILY_NAMES = {PERSISTENT: "persistent", SMALL: "small", MID: "mid", MID3: "mid3"}
FAMILY_IDS = {v: k for k, v in FAMILY_NAMES.items()}

GDN_ONE_WAVE_MAX_SEQ = 26
GDN_MID_BA_MAX_SEQ = 48
GDN_MID3_UNITS_PER_SM = 3
QKVZ_CTAS = 12288 // 128
SMALL_SMS_PER_SEQ = HK * 8 // 2
DECODE_MID3_MAX_Q_LEN = 6

_TP4_MODE = False

def set_tp4_mode(on: bool) -> None:
    global _TP4_MODE
    _TP4_MODE = bool(on)

@functools.cache
def ensure() -> None:
    if _TP4_MODE:
        from vllm.q36.tp4.sampler import ensure_tp4_ops

        ensure_tp4_ops(required=True)
        return
    load_ops(["gdn030"], required=True)
    for name in ("gdn030_decode", "gdn030_commit_layers", "gdn030_prefetch_state", "gdn030_commit_all",
                 "gdn030_mark_done", "gdn030_handover", "gdn030_cubin_decode"):
        try:
            torch.library.register_fake("q36_ops::" + name)(lambda *a, **k: None)
        except RuntimeError:
            pass

@dataclass(frozen=True)
class GdnDecode030:

    ba_fold_max: int
    small_max: int
    mid_max: int
    mid_ba_max: int
    mid3_max: int

    @staticmethod
    def for_sms(sms: int, hk: int = HK) -> GdnDecode030:
        one_wave = min(max(2 * sms // hk, 1), GDN_ONE_WAVE_MAX_SEQ)
        vr200 = 204 <= sms <= 216
        qkvz_c = (3072 if hk == 4 else 12288) // 128
        sm_per_seq = hk * 8 // 2
        small = min(max(-(-max(sms - qkvz_c, 0) // sm_per_seq), 1), one_wave)
        return GdnDecode030(
            ba_fold_max=one_wave,
            small_max=small,
            mid_max=one_wave,
            mid_ba_max=GDN_MID_BA_MAX_SEQ if vr200 else 0,
            mid3_max=GDN_MID3_UNITS_PER_SM * sms // hk if vr200 else 0,
        )

    def family(self, bd: int, bp: int, max_q: int) -> tuple[int, bool]:

        fold = bp == 0 and bd <= self.ba_fold_max
        small = fold and 0 < bd <= self.small_max
        if small:
            return SMALL, True
        if not fold and bp == 0 and self.mid_max < bd <= self.mid3_max and max_q <= DECODE_MID3_MAX_Q_LEN:
            return MID3, False
        if (bd <= self.mid_max) if fold else (bd <= self.mid_ba_max):
            return MID, fold
        return PERSISTENT, fold

def compact_sn(num_seqs: int, sms: int) -> bool:

    units = num_seqs * HK
    g = max(min(sms, units), 1)
    n = -(-units // g)
    r = units - (n - 1) * g
    return n >= 12 or (n >= 7 and 40 * r >= 9 * g)

def decode(
    *,
    qkvz: torch.Tensor,
    ba: torch.Tensor | None,
    xn: torch.Tensor | None,
    w_ba: torch.Tensor | None,
    params: torch.Tensor,
    ssm: torch.Tensor,
    conv: torch.Tensor,
    pend: torch.Tensor,
    cu_seqlens: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    pend_slots: torch.Tensor,
    n_commit: torch.Tensor,
    num_seqs: int,
    max_q: int,
    family: int,
    out: torch.Tensor | None = None,
    xq: torch.Tensor | None = None,
    xsf: torch.Tensor | None = None,
    quant_layout: int = 0,
    q_m: int = 0,
    ckpt_start: torch.Tensor | None = None,
    ckpt_dst: torch.Tensor | None = None,
    compact: int = -1,
    pdl: bool = True,
) -> None:
    ensure()
    fn = torch.ops.q36_ops.tp4_gdn030_decode if _TP4_MODE else torch.ops.q36_ops.gdn030_decode
    fn(
        qkvz, ba, xn, w_ba, params, ssm, conv, pend, cu_seqlens, positions, slots, pend_slots, n_commit, out, xq,
        xsf, quant_layout, q_m, ckpt_start, ckpt_dst, num_seqs, max_q, family, compact, pdl,
    )

def layer_table(layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:

    rows = []
    for ssm, conv, pend in layers:
        rows.append([ssm.data_ptr(), ssm.stride(0), conv.data_ptr(), conv.stride(0), pend.data_ptr(), pend.stride(0)])
    return torch.tensor(rows, dtype=torch.int64)

def commit_layers(
    table: torch.Tensor,
    n_commit: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    pend_slots: torch.Tensor,
    num_seqs: int,
    ckpt_table: torch.Tensor | None = None,
    reset: bool = True,
) -> None:
    ensure()
    fn = torch.ops.q36_ops.tp4_gdn030_commit_layers if _TP4_MODE else torch.ops.q36_ops.gdn030_commit_layers
    fn(table, n_commit, slots, positions, pend_slots, ckpt_table, num_seqs, reset)

def prefetch_state(
    ssm: torch.Tensor,
    conv: torch.Tensor,
    pend: torch.Tensor,
    w_ba: torch.Tensor | None,
    params: torch.Tensor | None,
    slots: torch.Tensor,
    pend_slots: torch.Tensor,
    num_seqs: int,
) -> None:
    ensure()
    fn = torch.ops.q36_ops.tp4_gdn030_prefetch_state if _TP4_MODE else torch.ops.q36_ops.gdn030_prefetch_state
    fn(ssm, conv, pend, w_ba, params, slots, pend_slots, num_seqs)

REPLAY, PROTO030 = 0, 1

def commit_all(layer_table, group_table, commit_table, commit_count, proto, num_layers: int, block: int, grid: int,
               reset: bool) -> None:

    fn = torch.ops.q36_ops.tp4_gdn030_commit_all if _TP4_MODE else torch.ops.q36_ops.gdn030_commit_all
    fn(layer_table, group_table, commit_table, commit_count, proto, num_layers, block, grid, reset)

def mark_done(commit_table, commit_count, proto) -> None:
    fn = torch.ops.q36_ops.tp4_gdn030_mark_done if _TP4_MODE else torch.ops.q36_ops.gdn030_mark_done
    fn(commit_table, commit_count, proto)

def handover(rslots, group_slots: list, proto, n_commit, ring_len, bt_h, commit_table, commit_count, num_seqs: int,
             step_proto: int) -> None:

    fn = torch.ops.q36_ops.tp4_gdn030_handover if _TP4_MODE else torch.ops.q36_ops.gdn030_handover
    fn(rslots, group_slots, proto, n_commit, ring_len, bt_h, commit_table, commit_count, num_seqs, step_proto)
