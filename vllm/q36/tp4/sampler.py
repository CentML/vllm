# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import has_op, load_ops
from vllm.q36.tp4 import comm

logger = init_logger(__name__)

@functools.cache
def ensure_tp4_ops(required: bool | None = None) -> bool:
    load_ops(["comm", "tp4"], required=required)
    if not has_op("tp4_sample_verify"):
        return False
    for name in (
        "tp4_sample_verify",
        "tp4_sample_verify_ex",
        "tp4_sample_draft",
        "tp4_sample_draft_ex",
        "tp4_sample_argmax",
        "tp4_gdn030_decode",
        "tp4_gdn030_commit_layers",
        "tp4_gdn030_prefetch_state",
        "tp4_gdn030_commit_all",
        "tp4_gdn030_mark_done",
        "tp4_gdn030_handover",
        "tp4_gdn_prepare_layer",
        "tp4_gdn_gated_norm",
        "tp4_gdn_gated_norm_mx",
        "tp4_attn_prep",
        "tp4_attn_gate",
        "tp4_attn_gate_quant",
        "tp4_attn_decode_kv4",
    ):
        try:
            torch.library.register_fake("q36_ops::" + name)(lambda *a, **k: None)
        except RuntimeError:
            pass
    return True

class TP4SampleWorkspace:

    def __init__(self, max_reqs: int, max_rows: int, local_vocab: int, max_drafts: int, device: torch.device):
        ensure_tp4_ops(required=True)
        self.device = device
        self.local_vocab = local_vocab
        self.max_reqs = max_reqs
        self.max_rows = max_rows
        self.max_drafts = max_drafts

        v_bytes = int(torch.ops.q36_ops.tp4_sample_verify_ws_bytes(max_reqs, max_rows, local_vocab))
        d_bytes = int(torch.ops.q36_ops.tp4_sample_draft_ws_bytes(max_reqs, local_vocab))
        a_bytes = int(torch.ops.q36_ops.tp4_sample_argmax_ws_bytes(max_reqs, local_vocab))
        self.ws = torch.empty(max(v_bytes, d_bytes, a_bytes, 256), dtype=torch.uint8, device=device)

        n_slots = max_reqs + 1
        self.dq_n = torch.zeros((n_slots, max_drafts), dtype=torch.int32, device=device)
        self.dq_id = torch.zeros((n_slots, max_drafts, 32), dtype=torch.int32, device=device)
        self.dq_logq = torch.zeros((n_slots, max_drafts, 32), dtype=torch.float32, device=device)

        self.out_i32 = torch.zeros((max_reqs, max_drafts + 1), dtype=torch.int32, device=device)
        self.num_out_i32 = torch.empty((max_reqs,), dtype=torch.int32, device=device)
        self.draft_i32 = torch.empty((max_reqs,), dtype=torch.int32, device=device)
        self.prev_drafts_i32 = torch.empty((max_drafts, max_reqs), dtype=torch.int32, device=device)

        self.has_ex = has_op("tp4_sample_draft_ex")
        self.draft_i64 = torch.zeros((max_drafts, max_reqs), dtype=torch.int64, device=device)

        self.has_verify_ex = has_op("tp4_sample_verify_ex")
        self.out_i64 = torch.zeros((max_reqs, max_drafts + 1), dtype=torch.int64, device=device)
        self.num_rej_i32 = torch.zeros((max_reqs,), dtype=torch.int32, device=device)

    def verify(
        self,
        logits: torch.Tensor,
        cu_rows: torch.Tensor,
        slots: torch.Tensor,
        kv_lens: torch.Tensor,
        drafts_i32: torch.Tensor | None,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        presence: torch.Tensor,
        repetition: torch.Tensor,
        seeds: torch.Tensor,
        prompt_bits: torch.Tensor,
        output_bits: torch.Tensor,
        max_rows_per_req: int,
        *,
        use_dq: bool = True,
        pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = comm.get_comm()
        xch, gch = ctx.sample_xch, ctx.sample_gch
        n = cu_rows.shape[0] - 1
        out_i32 = self.out_i32[:n, :max_rows_per_req]
        num_out = self.num_out_i32[:n]
        torch.ops.q36_ops.tp4_sample_verify(
            xch.peer, xch.counter, xch.slot_bytes, xch.max_rows,
            gch.peer, gch.counter, gch.slot_bytes, gch.max_rows, xch.rank, xch.world,
            out_i32, num_out, None, logits, cu_rows, None, slots, kv_lens, drafts_i32,
            temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits,
            self.dq_n if use_dq else None, self.dq_id if use_dq else None, self.dq_logq if use_dq else None,
            self.ws, max_rows_per_req, pdl,
        )
        sampled_i64 = out_i32.to(torch.int64)

        rows_per_req = cu_rows[1:] - cu_rows[:-1]
        num_rejected = (rows_per_req - num_out).clamp_min_(0)
        return sampled_i64, num_out.clone(), num_rejected

    def verify_ex(
        self,
        logits: torch.Tensor,
        cu_rows: torch.Tensor,
        slots: torch.Tensor,
        kv_lens: torch.Tensor,
        drafts_i32: torch.Tensor | None,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        presence: torch.Tensor,
        repetition: torch.Tensor,
        seeds: torch.Tensor,
        prompt_bits: torch.Tensor,
        output_bits: torch.Tensor,
        max_rows_per_req: int,
        *,
        use_dq: bool = True,
        pdl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        ctx = comm.get_comm()
        xch, gch = ctx.sample_xch, ctx.sample_gch
        n = cu_rows.shape[0] - 1
        out_i32 = self.out_i32[:n, :max_rows_per_req]
        out_i64 = self.out_i64[:n, :max_rows_per_req]
        num_out = self.num_out_i32[:n]
        num_rej = self.num_rej_i32[:n]
        torch.ops.q36_ops.tp4_sample_verify_ex(
            xch.peer, xch.counter, xch.slot_bytes, xch.max_rows,
            gch.peer, gch.counter, gch.slot_bytes, gch.max_rows, xch.rank, xch.world,
            out_i32, num_out, out_i64, num_rej, logits, cu_rows, slots, kv_lens, drafts_i32,
            temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits,
            self.dq_n if use_dq else None, self.dq_id if use_dq else None, self.dq_logq if use_dq else None,
            self.ws, max_rows_per_req, pdl,
        )
        return out_i64, num_out, num_rej

    def draft(
        self,
        logits: torch.Tensor,
        draft_pass: int,
        slots: torch.Tensor,
        positions_i32: torch.Tensor,
        prev_i32: torch.Tensor | None,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        presence: torch.Tensor,
        repetition: torch.Tensor,
        seeds: torch.Tensor,
        prompt_bits: torch.Tensor,
        output_bits: torch.Tensor,
        *,
        pdl: bool = True,
    ) -> torch.Tensor:
        ctx = comm.get_comm()
        xch = ctx.sample_xch
        n = logits.shape[0]
        out_i32 = self.prev_drafts_i32[draft_pass, :n] if draft_pass < self.max_drafts else self.draft_i32[:n]
        torch.ops.q36_ops.tp4_sample_draft(
            xch.peer, xch.counter, xch.slot_bytes, xch.max_rows, xch.rank, xch.world,
            out_i32, logits, draft_pass, slots, positions_i32, prev_i32,
            temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits,
            self.dq_n, self.dq_id, self.dq_logq, None, self.ws, pdl,
        )
        return out_i32.to(torch.int64)

    def draft_ex(
        self,
        logits: torch.Tensor,
        draft_pass: int,
        slots: torch.Tensor,
        positions: torch.Tensor,
        prev_i32: torch.Tensor | None,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        presence: torch.Tensor,
        repetition: torch.Tensor,
        seeds: torch.Tensor,
        prompt_bits: torch.Tensor,
        output_bits: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        rider: tuple | None = None,
        pdl: bool = True,
    ) -> torch.Tensor:

        ctx = comm.get_comm()
        xch = ctx.sample_xch
        n = logits.shape[0]
        out_i32 = self.prev_drafts_i32[draft_pass, :n] if draft_pass < self.max_drafts else self.draft_i32[:n]
        out64 = out if out is not None else self.draft_i64[draft_pass, :n]
        r_src, r_dst, r_req, *r_more = rider if rider is not None else (None, None, None)
        r_rows = r_more[0] if r_more else None
        torch.ops.q36_ops.tp4_sample_draft_ex(
            xch.peer, xch.counter, xch.slot_bytes, xch.max_rows, xch.rank, xch.world,
            out_i32, out64, logits, draft_pass, slots[:n], positions[:n], prev_i32,
            temperature, top_k, top_p, presence, repetition, seeds, prompt_bits, output_bits,
            self.dq_n, self.dq_id, self.dq_logq, r_src, r_dst, r_req, self.ws, pdl, r_rows,
        )
        return out64 if out is not None else out64[:n]

    def argmax(self, logits: torch.Tensor, *, pdl: bool = True) -> torch.Tensor:
        ctx = comm.get_comm()
        xch = ctx.sample_xch
        n = logits.shape[0]
        out_i32 = self.draft_i32[:n]
        torch.ops.q36_ops.tp4_sample_argmax(
            xch.peer, xch.counter, xch.slot_bytes, xch.max_rows, xch.rank, xch.world,
            out_i32, logits, self.ws, pdl,
        )
        return out_i32.to(torch.int64)
