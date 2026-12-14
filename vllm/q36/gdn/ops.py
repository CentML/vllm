# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import load_ops

HK, HV, D = 16, 32, 128
CONV_DIM = 8192
QKVZ_DIM = CONV_DIM + HV * D
BA_DIM = 64
HIDDEN = 2048
MAX_Q = 7
REPLAY_CAP = 16
PEND_BYTES = 198_656
PARAM_BYTES = 4 * CONV_DIM * 2 + HV * 4 * 2 + D * 4
CKPT_EVERY = 128

PERSISTENT, SMALL = 0, 1

def pend_bound(max_q: int) -> int:

    return max_q if max_q > 6 else 6

@functools.cache
def ensure() -> None:
    load_ops(["gdn"], required=True)
    _register_fakes()

def _register_fakes() -> None:
    lib = "q36_ops::"

    def fake_none(*args, **kwargs):
        return None

    for name in (
        "gdn_prepare_layer",
        "gdn_gated_norm",
        "gdn_decode",
        "gdn_replay_advance",
        "gdn_commit",
        "gdn_prefetch_state",
    ):
        try:
            torch.library.register_fake(lib + name)(fake_none)
        except RuntimeError:
            pass
    for name in ("gdn_step_advance", "gdn_publish", "gdn_commit_all", "gdn_reset_slots",
                 "gdn_gated_norm_mx"):
        try:
            torch.library.register_fake(lib + name)(fake_none)
        except RuntimeError:
            pass

def prepare_layer(
    params: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
) -> None:

    ensure()
    bf = torch.bfloat16
    torch.ops.q36_ops.gdn_prepare_layer(
        params,
        conv_w.reshape(CONV_DIM, 1, 4).to(bf).contiguous(),
        a_log.reshape(HV).to(bf).contiguous(),
        dt_bias.reshape(HV).to(bf).contiguous(),
        norm_w.reshape(D).to(bf).contiguous(),
    )

def gated_norm(out: torch.Tensor, o: torch.Tensor, z: torch.Tensor, params: torch.Tensor) -> None:
    ensure()
    torch.ops.q36_ops.gdn_gated_norm(out, o, z, params)

def gated_norm_mx(xq: torch.Tensor, xsf: torch.Tensor, o: torch.Tensor, z: torch.Tensor, params: torch.Tensor,
                  row_lo: torch.Tensor | None, q_m: int) -> None:

    ensure()
    torch.ops.q36_ops.gdn_gated_norm_mx(xq, xsf, o, z, params, row_lo, q_m)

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
    rslots: torch.Tensor | None,
    n_commit: torch.Tensor,
    ring_len: torch.Tensor,
    out: torch.Tensor | None,
    num_seqs: int,
    max_q: int,
    family: int,
    xq: torch.Tensor | None = None,
    xsf: torch.Tensor | None = None,
    quant_layout: int = 0,
    q_m: int = 0,
    ck_ssm: torch.Tensor | None = None,
    ck_conv: torch.Tensor | None = None,
    ckpt_start: torch.Tensor | None = None,
    ckpt_dst: torch.Tensor | None = None,
    pdl: bool = True,
    pdl_trigger: int = 1,
) -> None:

    ensure()
    if pdl_trigger == 1:
        torch.ops.q36_ops.gdn_decode(
            qkvz, ba, xn, w_ba, params, ssm, conv, pend, cu_seqlens, positions, slots, rslots, n_commit, ring_len,
            out, xq, xsf, quant_layout, q_m, ck_ssm, ck_conv, ckpt_start, ckpt_dst, num_seqs, max_q, family, pdl,
        )
    else:
        torch.ops.q36_ops.gdn_decode(
            qkvz, ba, xn, w_ba, params, ssm, conv, pend, cu_seqlens, positions, slots, rslots, n_commit, ring_len,
            out, xq, xsf, quant_layout, q_m, ck_ssm, ck_conv, ckpt_start, ckpt_dst, num_seqs, max_q, family, pdl,
            None, pdl_trigger,
        )

def replay_advance(
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    rslots: torch.Tensor | None,
    n_commit: torch.Tensor,
    ring_len: torch.Tensor,
    num_seqs: int,
    max_q: int,
    flush_all: bool,
) -> None:
    ensure()
    torch.ops.q36_ops.gdn_replay_advance(cu_seqlens, slots, rslots, n_commit, ring_len, num_seqs, max_q, flush_all)

def commit(
    *,
    ssm: torch.Tensor,
    conv: torch.Tensor,
    pend: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    rslots: torch.Tensor | None,
    n_commit: torch.Tensor,
    ring_len: torch.Tensor,
    num_seqs: int,
    ck_ssm: torch.Tensor | None = None,
    ck_conv: torch.Tensor | None = None,
    ckpt_start: torch.Tensor | None = None,
    ckpt_dst: torch.Tensor | None = None,
    pdl: bool = True,
) -> None:

    ensure()
    torch.ops.q36_ops.gdn_commit(
        ssm, conv, pend, positions, slots, rslots, n_commit, ring_len, ck_ssm, ck_conv, ckpt_start, ckpt_dst,
        num_seqs, pdl,
    )

def prefetch_state(
    ssm: torch.Tensor,
    conv: torch.Tensor,
    pend: torch.Tensor,
    w_ba: torch.Tensor | None,
    params: torch.Tensor | None,
    slots: torch.Tensor,
    rslots: torch.Tensor | None,
    num_seqs: int,
) -> None:
    ensure()
    torch.ops.q36_ops.gdn_prefetch_state(ssm, conv, pend, w_ba, params, slots, rslots, num_seqs)

COMMIT_ENTRY_INTS = 8

def step_advance(cu_seqlens, rslots, n_commit, ring_len, decoded, num_seqs: int, max_q: int, flush_all: bool):

    torch.ops.q36_ops.gdn_step_advance(cu_seqlens, rslots, n_commit, ring_len, decoded, num_seqs, max_q, flush_all)

def publish(n_commit, ring_len, decoded, idx_mapping, num_sampled, num_sampled_scalar: int, num_computed, state_col,
            commit_table, commit_count, num_rows: int, block: int):
    torch.ops.q36_ops.gdn_publish(n_commit, ring_len, decoded, idx_mapping, num_sampled, num_sampled_scalar,
                                  num_computed, state_col, commit_table, commit_count, num_rows, block)

def commit_all(layer_table, group_table, commit_table, commit_count, num_layers: int, block: int, grid: int):
    torch.ops.q36_ops.gdn_commit_all(layer_table, group_table, commit_table, commit_count, num_layers, block, grid)

def reset_slots(n_commit, ring_len, decoded, rslots):
    torch.ops.q36_ops.gdn_reset_slots(n_commit, ring_len, decoded, rslots)
