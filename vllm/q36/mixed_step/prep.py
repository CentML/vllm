# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36.flags_mixed_graphs import MIXED_PREP

logger = init_logger(__name__)

_RING = 4
_ALIGN = 16

def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN

@functools.cache
def enabled() -> bool:
    on = bool(MIXED_PREP)
    if on:
        ensure_ops()
    return on

@functools.cache
def ensure_ops() -> None:
    from vllm.q36.mixed_step.ops import ensure_ops as _ens

    _ens()
    try:
        torch.library.register_fake("q36_ops::host_mixed_prep")(lambda *a, **k: None)
    except RuntimeError:
        pass

def static_ok(runner: Any) -> bool:

    from vllm.q36.host_runtime.decode_prep import FusedDecodePrep

    return FusedDecodePrep.static_ok(runner) and not runner.is_encoder_decoder

class FusedMixedPrep:

    def __init__(self, runner: Any) -> None:
        ensure_ops()
        self.device = dev = runner.device
        max_reqs = runner.max_num_reqs
        max_tokens = runner.input_buffers.max_num_tokens

        self.o_qsl = _al(8 * max_reqs)
        self.o_cu = _al(self.o_qsl + 4 * (max_reqs + 1))
        self.slot_bytes = _al(self.o_cu + 4 * (max_reqs + 1))
        self.dev = [torch.zeros(self.slot_bytes, dtype=torch.uint8, device=dev) for _ in range(_RING)]
        self.host = [torch.zeros(self.slot_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(_RING)]
        self.host_np = [t.numpy() for t in self.host]
        self.exp_idx = [torch.zeros(max_tokens, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.exp_pos = [torch.zeros(max_tokens, dtype=torch.int32, device=dev) for _ in range(_RING)]
        self.logits_idx = [torch.zeros(max_tokens, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.zeros_pos = torch.zeros(max_reqs, dtype=torch.int32, device=dev)
        self.copy_stream = torch.cuda.Stream(device=dev)
        self.copied = [torch.cuda.Event() for _ in range(_RING)]
        self.released: list[torch.cuda.Event | None] = [None] * _RING
        self.slot = 0
        self.steps = 0
        self.max_reqs = max_reqs

        from vllm.q36.flags_r6_prefill import R6_PREFILL_PREP_LEAN

        self.lean = bool(R6_PREFILL_PREP_LEAN)
        if self.lean:
            import vllm.envs as envs
            from vllm.config import CUDAGraphMode
            from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints
            from vllm.v1.worker.gpu.input_batch import InputBatch

            self._skip_padding = bool(envs.VLLM_MOE_SKIP_PADDING)
            self._full = CUDAGraphMode.FULL
            self._align_ckpt = align_mamba_prefill_checkpoints
            self._input_batch_cls = InputBatch
            self._dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            self._main: torch.cuda.Stream | None = None
            self._main_id = -1
            cs = self.copy_stream
            self._cs_args = (cs.stream_id, cs.device_index, cs.device_type)

    def _views(self, s: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dev[s]
        idx = d[: 8 * n].view(torch.int64)
        qsl = d[self.o_qsl : self.o_qsl + 4 * (n + 1)].view(torch.int32)
        cu = d[self.o_cu : self.o_cu + 4 * (n + 1)].view(torch.int32)
        return idx, qsl, cu

    def prepare(
        self, runner: Any, scheduler_output: Any, batch_req_state: Any, batch_desc: Any
    ) -> tuple[Any, tuple[torch.Tensor, ...], torch.Tensor, dict[str, Any]] | None:
        if self.lean:
            return self._prepare_lean(runner, scheduler_output, batch_req_state, batch_desc)
        from vllm.config import CUDAGraphMode
        from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints
        from vllm.v1.worker.gpu.input_batch import InputBatch

        if batch_desc.cg_mode == CUDAGraphMode.FULL or batch_desc.num_ubatches > 1:
            return None
        if batch_req_state.max_seq_len_np is not None:
            return None
        n = len(batch_req_state.req_ids)
        nst = batch_req_state.num_scheduled_tokens
        num_tokens = int(batch_req_state.num_tokens)
        if n < 1 or n > self.max_reqs:
            return None
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        has_drafts = bool(draft_tokens)
        ndraft = None
        if has_drafts:
            ndraft = batch_req_state.num_draft_tokens_np
            if ndraft is None:
                ndraft = np.zeros(n, dtype=np.int32)
            num_logits = ndraft + 1
            assert (nst >= num_logits).all()
        else:
            num_logits = np.ones(n, dtype=np.int32)

        qsl_np = np.empty(self.max_reqs + 1, dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(nst, out=qsl_np[1 : n + 1])
        if int(qsl_np[n]) != num_tokens:
            return None
        qsl_np[n + 1 :] = num_tokens
        cu_np = np.empty(n + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(num_logits, out=cu_np[1:])
        total_logits = int(cu_np[n])

        num_reqs_padded = batch_desc.num_reqs or n
        num_tokens_padded = max(num_tokens, batch_desc.num_tokens)
        bt = runner.block_tables
        ib = runner.input_buffers
        rs = runner.req_states
        main = torch.cuda.current_stream(self.device)
        s = self.slot
        prev = (s - 1) % _RING
        self.slot = (s + 1) % _RING
        if self.steps:
            ev = self.released[prev]
            if ev is None:
                ev = self.released[prev] = torch.cuda.Event()
            ev.record(main)

        self.copied[s].synchronize()
        h = self.host_np[s]
        h[: 8 * n].view(np.int64)[:] = batch_req_state.idx_mapping_np
        h[self.o_qsl : self.o_qsl + 4 * (n + 1)].view(np.int32)[:] = qsl_np[: n + 1]
        h[self.o_cu : self.o_cu + 4 * (n + 1)].view(np.int32)[:] = cu_np
        nbytes = self.o_cu + 4 * (n + 1)
        with torch.cuda.stream(self.copy_stream):
            rel = self.released[s]
            if rel is not None:
                self.copy_stream.wait_event(rel)
            self.dev[s][:nbytes].copy_(self.host[s][:nbytes], non_blocking=True)
            self.copied[s].record(self.copy_stream)
        main.wait_event(self.copied[s])
        idx, qsl, cu = self._views(s, n)

        num_bt_rows = max(num_reqs_padded, bt._num_dirty_rows)
        bt._num_dirty_rows = n
        rope = getattr(runner.model_state, "rope_state", None)
        text = getattr(rope, "_q36_text", None) if rope is not None else None
        logits_indices = self.logits_idx[s][:total_logits]
        if has_drafts:
            exp_idx = self.exp_idx[s][:total_logits]
            exp_pos = self.exp_pos[s][:total_logits]
        else:
            exp_idx = idx
            exp_pos = self.zeros_pos[:n]
        import vllm.envs as envs

        torch.ops.q36_ops.host_mixed_prep(
            idx, qsl, cu, n, num_bt_rows, num_tokens, num_tokens_padded, bool(batch_req_state.has_prefill),
            rs.num_computed_tokens.gpu, rs.prefill_len.gpu, rs.all_token_ids.gpu, rs.last_sampled_tokens,
            rs.draft_tokens, rs.next_prefill_tokens,
            ib.query_start_loc, ib.positions, ib.seq_lens, ib.input_ids,
            ib.is_padding if envs.VLLM_MOE_SKIP_PADDING else None,
            exp_idx if has_drafts else None, exp_pos if has_drafts else None, logits_indices,
            bt.block_table_ptrs, bt.input_block_table_ptrs, bt.block_table_strides, bt.num_blocks.gpu,
            bt.block_sizes_tensor, bt.slot_mapping_enabled, bt.slot_mappings,
            None if rope is None else rope.positions, None if rope is None else rope.prefill_positions.gpu,
            None if rope is None else rope.prefill_delta.gpu, None if text is None else text.gpu,
        )
        if self.steps == 0:
            logger.info("q36 fused mixed prep engaged (first step: %d rows, %d tokens)", n, num_tokens)
        self.steps += 1

        num_computed_tokens_np = rs.num_computed_tokens_np[batch_req_state.idx_mapping_np]
        seq_ub = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(num_computed_tokens_np, nst, out=seq_ub[:n])
        input_batch = InputBatch(
            req_ids=batch_req_state.req_ids,
            num_reqs=n,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx,
            idx_mapping_np=batch_req_state.idx_mapping_np,
            expanded_idx_mapping=exp_idx,
            expanded_local_pos=exp_pos,
            num_scheduled_tokens=nst,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_padded,
            num_draft_tokens=int(ndraft.sum()) if has_drafts else 0,
            num_draft_tokens_per_req=ndraft if has_drafts else None,
            num_admitted_draft_tokens=None,
            query_start_loc=ib.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=qsl_np[: num_reqs_padded + 1],
            seq_lens=ib.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_ub),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=None,
            input_ids=ib.input_ids[:num_tokens_padded],
            positions=ib.positions[:num_tokens_padded],
            is_padding=ib.is_padding[:num_tokens_padded],
            logits_indices=logits_indices,
            cu_num_logits=cu,
            cu_num_logits_np=cu_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
            mamba_prefill_checkpoints=align_mamba_prefill_checkpoints(
                scheduler_output.mamba_prefill_checkpoints, batch_req_state.req_ids
            ),
        )
        block_tables = tuple(t[:num_reqs_padded] for t in bt.input_block_tables)
        slot_mappings = bt.slot_mappings[:, :num_tokens_padded]
        extra_inputs: dict[str, Any] = {}
        if rope is not None:
            extra_inputs["positions"] = rope.get_positions(num_tokens_padded)
        return input_batch, block_tables, slot_mappings, extra_inputs

    def _main_stream(self) -> torch.cuda.Stream:

        sid = torch._C._cuda_getCurrentStream(self._dev_idx)[0]
        if sid != self._main_id or self._main is None:
            self._main = torch.cuda.current_stream(self.device)
            self._main_id = self._main.stream_id
        return self._main

    def _prepare_lean(
        self, runner: Any, scheduler_output: Any, batch_req_state: Any, batch_desc: Any
    ) -> tuple[Any, tuple[torch.Tensor, ...], torch.Tensor, dict[str, Any]] | None:

        if batch_desc.cg_mode == self._full or batch_desc.num_ubatches > 1:
            return None
        if batch_req_state.max_seq_len_np is not None:
            return None
        n = len(batch_req_state.req_ids)
        nst = batch_req_state.num_scheduled_tokens
        num_tokens = int(batch_req_state.num_tokens)
        if n < 1 or n > self.max_reqs:
            return None
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        has_drafts = bool(draft_tokens)
        ndraft = None
        if has_drafts:
            ndraft = batch_req_state.num_draft_tokens_np
            if ndraft is None:
                ndraft = np.zeros(n, dtype=np.int32)
            num_logits = ndraft + 1
            assert (nst >= num_logits).all()
        else:
            num_logits = np.ones(n, dtype=np.int32)

        qsl_np = np.empty(self.max_reqs + 1, dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(nst, out=qsl_np[1 : n + 1])
        if int(qsl_np[n]) != num_tokens:
            return None
        qsl_np[n + 1 :] = num_tokens
        cu_np = np.empty(n + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(num_logits, out=cu_np[1:])
        total_logits = int(cu_np[n])

        num_reqs_padded = batch_desc.num_reqs or n
        num_tokens_padded = max(num_tokens, batch_desc.num_tokens)
        bt = runner.block_tables
        ib = runner.input_buffers
        rs = runner.req_states
        main = self._main_stream()
        s = self.slot
        prev = (s - 1) % _RING
        self.slot = (s + 1) % _RING
        if self.steps:
            ev = self.released[prev]
            if ev is None:
                ev = self.released[prev] = torch.cuda.Event()
            ev.record(main)

        self.copied[s].synchronize()
        h = self.host_np[s]
        h[: 8 * n].view(np.int64)[:] = batch_req_state.idx_mapping_np
        h[self.o_qsl : self.o_qsl + 4 * (n + 1)].view(np.int32)[:] = qsl_np[: n + 1]
        h[self.o_cu : self.o_cu + 4 * (n + 1)].view(np.int32)[:] = cu_np
        nbytes = self.o_cu + 4 * (n + 1)
        cs = self.copy_stream
        torch._C._cuda_setStream(*self._cs_args)
        try:
            rel = self.released[s]
            if rel is not None:
                cs.wait_event(rel)
            self.dev[s][:nbytes].copy_(self.host[s][:nbytes], non_blocking=True)
            self.copied[s].record(cs)
        finally:
            torch._C._cuda_setStream(main.stream_id, main.device_index, main.device_type)
        main.wait_event(self.copied[s])
        idx, qsl, cu = self._views(s, n)

        num_bt_rows = max(num_reqs_padded, bt._num_dirty_rows)
        bt._num_dirty_rows = n
        rope = getattr(runner.model_state, "rope_state", None)
        text = getattr(rope, "_q36_text", None) if rope is not None else None
        logits_indices = self.logits_idx[s][:total_logits]
        if has_drafts:
            exp_idx = self.exp_idx[s][:total_logits]
            exp_pos = self.exp_pos[s][:total_logits]
        else:
            exp_idx = idx
            exp_pos = self.zeros_pos[:n]

        torch.ops.q36_ops.host_mixed_prep(
            idx, qsl, cu, n, num_bt_rows, num_tokens, num_tokens_padded, bool(batch_req_state.has_prefill),
            rs.num_computed_tokens.gpu, rs.prefill_len.gpu, rs.all_token_ids.gpu, rs.last_sampled_tokens,
            rs.draft_tokens, rs.next_prefill_tokens,
            ib.query_start_loc, ib.positions, ib.seq_lens, ib.input_ids,
            ib.is_padding if self._skip_padding else None,
            exp_idx if has_drafts else None, exp_pos if has_drafts else None, logits_indices,
            bt.block_table_ptrs, bt.input_block_table_ptrs, bt.block_table_strides, bt.num_blocks.gpu,
            bt.block_sizes_tensor, bt.slot_mapping_enabled, bt.slot_mappings,
            None if rope is None else rope.positions, None if rope is None else rope.prefill_positions.gpu,
            None if rope is None else rope.prefill_delta.gpu, None if text is None else text.gpu,
        )
        if self.steps == 0:
            logger.info("q36 fused mixed prep engaged (first step: %d rows, %d tokens; r6 lean host path)", n,
                        num_tokens)
        self.steps += 1

        num_computed_tokens_np = rs.num_computed_tokens_np[batch_req_state.idx_mapping_np]
        seq_ub = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(num_computed_tokens_np, nst, out=seq_ub[:n])
        input_batch = self._input_batch_cls(
            req_ids=batch_req_state.req_ids,
            num_reqs=n,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx,
            idx_mapping_np=batch_req_state.idx_mapping_np,
            expanded_idx_mapping=exp_idx,
            expanded_local_pos=exp_pos,
            num_scheduled_tokens=nst,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_padded,
            num_draft_tokens=int(ndraft.sum()) if has_drafts else 0,
            num_draft_tokens_per_req=ndraft if has_drafts else None,
            num_admitted_draft_tokens=None,
            query_start_loc=ib.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=qsl_np[: num_reqs_padded + 1],
            seq_lens=ib.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_ub),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=None,
            input_ids=ib.input_ids[:num_tokens_padded],
            positions=ib.positions[:num_tokens_padded],
            is_padding=ib.is_padding[:num_tokens_padded],
            logits_indices=logits_indices,
            cu_num_logits=cu,
            cu_num_logits_np=cu_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
            mamba_prefill_checkpoints=self._align_ckpt(
                scheduler_output.mamba_prefill_checkpoints, batch_req_state.req_ids
            ),
        )
        block_tables = tuple(t[:num_reqs_padded] for t in bt.input_block_tables)
        slot_mappings = bt.slot_mappings[:, :num_tokens_padded]
        extra_inputs: dict[str, Any] = {}
        if rope is not None:
            extra_inputs["positions"] = rope.get_positions(num_tokens_padded)
        return input_batch, block_tables, slot_mappings, extra_inputs

