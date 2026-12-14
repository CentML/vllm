# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

import torch

from vllm.q36 import has_op, load_ops

AREA = "mtp-sampler"
DRAFT_TOP_K = 32
MAX_ROWS_PER_REQ = 16
NVFP4_HEAD_MAX_M = 32

@functools.cache
def ensure(required: bool | None = None) -> bool:

    load_ops([AREA], required=required)
    if not has_op("mtp_sample_verify"):
        return False

    @torch.library.register_fake("q36_ops::mtp_sample_verify")
    def _verify_fake(logits, draft_sampled, cu_num_logits, *args):
        max_rows = args[14]
        n = cu_num_logits.shape[0] - 1
        return (
            logits.new_empty((n, max_rows), dtype=torch.int64),
            logits.new_empty((n,), dtype=torch.int32),
            logits.new_empty((n,), dtype=torch.int32),
        )

    @torch.library.register_fake("q36_ops::mtp_sample_draft")
    def _draft_fake(logits, *args):
        return logits.new_empty((logits.shape[0],), dtype=torch.int64)

    if has_op("mtp_sample_draft_adv"):

        @torch.library.register_fake("q36_ops::mtp_sample_draft_adv")
        def _draft_adv_fake(logits, *args):
            return logits.new_empty((logits.shape[0],), dtype=torch.int64)

    if has_op("mtp_sample_draft_out"):

        @torch.library.register_fake("q36_ops::mtp_sample_draft_out")
        def _draft_out_fake(logits, *args):
            return None

        @torch.library.register_fake("q36_ops::mtp_sample_draft_q36")
        def _draft_q36_fake(logits, *args):
            return logits.new_empty((logits.shape[0],), dtype=torch.int64)

    @torch.library.register_fake("q36_ops::mtp_nvfp4_head")
    def _head_fake(x, wq, wsf, rs, pdl):
        return x.new_empty((x.shape[0], rs.shape[0]))

    @torch.library.register_fake("q36_ops::mtp_nvfp4_head_prep")
    def _prep_fake(w):
        n, k = w.shape
        return (
            w.new_empty((n * k // 2,), dtype=torch.uint8),
            w.new_empty((n * k // 16,), dtype=torch.uint8),
            w.new_empty((n,), dtype=torch.float32),
        )

    return True

def verify(
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    presence: torch.Tensor,
    repetition: torch.Tensor,
    seeds: torch.Tensor,
    prompt_bits: torch.Tensor,
    output_bits: torch.Tensor,
    law: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    max_rows: int,
    *,
    seq_lens: torch.Tensor | None = None,
    prefill_len: torch.Tensor | None = None,
    row_slot: torch.Tensor | None = None,
    row_pos: torch.Tensor | None = None,
    pdl: bool = False,
    tok_ids: torch.Tensor | None = None,
    tok_pos: torch.Tensor | None = None,
    logit_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    q_n, q_ids, q_val, q_lse = law if law is not None else (None, None, None, None)
    return torch.ops.q36_ops.mtp_sample_verify(
        logits,
        draft_sampled,
        cu_num_logits,
        positions,
        idx_mapping,
        temperature,
        top_k,
        top_p,
        presence,
        repetition,
        seeds,
        prompt_bits,
        output_bits,
        q_n,
        q_ids,
        q_val,
        q_lse,
        max_rows,
        seq_lens,
        prefill_len,
        row_slot,
        row_pos,
        pdl,
        tok_ids,
        tok_pos,
        logit_idx,
    )

def draft(
    logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    draft_top_k: torch.Tensor,
    top_p: torch.Tensor,
    presence: torch.Tensor,
    repetition: torch.Tensor,
    seeds: torch.Tensor,
    prompt_bits: torch.Tensor,
    output_bits: torch.Tensor,
    law: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    draft_step: torch.Tensor,
    pdl: bool = False,
    prep_mode: int = 0,
    adv: dict | None = None,
    out: torch.Tensor | None = None,
    q36_max_rows: int = 0,
    rider: tuple | None = None,
) -> torch.Tensor:

    q_n, q_ids, q_val, q_lse = law

    if out is not None and adv is None:

        r_src, r_dst, r_req = rider if rider is not None else (None, None, None)
        torch.ops.q36_ops.mtp_sample_draft_out(
            logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence, repetition,
            seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode, out, q36_max_rows,
            r_src, r_dst, r_req,
        )
        return out
    if q36_max_rows != 0 and adv is None:
        return torch.ops.q36_ops.mtp_sample_draft_q36(
            logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence, repetition,
            seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode, q36_max_rows,
        )
    if adv is not None:
        return torch.ops.q36_ops.mtp_sample_draft_adv(
            logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence, repetition,
            seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, adv["step_t"], pdl, prep_mode,
            adv["hidden_src"], adv["hidden_dst"], adv["input_ids"], adv["positions"], adv["seq_lens"],
            adv["step_counter"], adv["max_model_len"], adv["slots"], adv["meta"], adv["step"], adv["k"],
        )
    if prep_mode:
        return torch.ops.q36_ops.mtp_sample_draft(
            logits, draft_tokens, positions, idx_mapping, temperature, draft_top_k, top_p, presence, repetition,
            seeds, prompt_bits, output_bits, q_n, q_ids, q_val, q_lse, draft_step, pdl, prep_mode,
        )
    return torch.ops.q36_ops.mtp_sample_draft(
        logits,
        draft_tokens,
        positions,
        idx_mapping,
        temperature,
        draft_top_k,
        top_p,
        presence,
        repetition,
        seeds,
        prompt_bits,
        output_bits,
        q_n,
        q_ids,
        q_val,
        q_lse,
        draft_step,
        pdl,
    )

def nvfp4_head_prep(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    return torch.ops.q36_ops.mtp_nvfp4_head_prep(w.contiguous())

def nvfp4_head(
    x: torch.Tensor, wq: torch.Tensor, wsf: torch.Tensor, rs: torch.Tensor, pdl: bool = True
) -> torch.Tensor:

    return torch.ops.q36_ops.mtp_nvfp4_head(x, wq, wsf, rs, pdl)

def nvfp4_head_rows(
    x: torch.Tensor, rows: torch.Tensor, wq: torch.Tensor, wsf: torch.Tensor, rs: torch.Tensor, pdl: bool = True
) -> torch.Tensor:

    return torch.ops.q36_ops.mtp_nvfp4_head_rows(x, rows, wq, wsf, rs, pdl)

def nvfp4_head_plan(like: torch.Tensor, m: int, n: int, k: int) -> list[int]:
    return list(torch.ops.q36_ops.mtp_nvfp4_head_plan(like, m, n, k))
