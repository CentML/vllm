# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36.flags_host_runtime import FUSED_DECODE_PREP
from vllm.q36.host_runtime import ensure_ops

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

_RING = 4

@functools.cache
def enabled() -> bool:
    on = bool(FUSED_DECODE_PREP)
    if on:
        ensure_ops()
    return on

def _register_fake() -> None:
    try:
        torch.library.register_fake("q36_ops::host_decode_prep")(lambda *a, **k: None)
    except RuntimeError:
        pass

class FusedDecodePrep:

    def __init__(self, runner: Any) -> None:
        ensure_ops()
        _register_fake()
        self.device = runner.device
        max_reqs = runner.max_num_reqs
        max_tokens = runner.input_buffers.max_num_tokens
        dev = self.device

        self.idx = [torch.zeros(max_reqs, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.cu = [torch.zeros(max_reqs + 1, dtype=torch.int32, device=dev) for _ in range(_RING)]
        self.exp_idx = [torch.zeros(max_tokens, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.exp_pos = [torch.zeros(max_tokens, dtype=torch.int32, device=dev) for _ in range(_RING)]
        self.logits_idx = [torch.zeros(max_tokens, dtype=torch.int64, device=dev) for _ in range(_RING)]
        self.staging = [torch.zeros(max_reqs, dtype=torch.int64, pin_memory=True) for _ in range(_RING)]
        self.staging_np = [t.numpy() for t in self.staging]

        self.copy_stream = torch.cuda.Stream(device=dev)
        self.copied = [torch.cuda.Event() for _ in range(_RING)]

        self.released: list[torch.cuda.Event | None] = [None] * _RING
        self.slot = 0
        self.steps = 0

    @staticmethod
    def static_ok(runner: Any) -> bool:

        from vllm.v1.worker.gpu.input_batch import InputBuffers  # noqa: F401

        bt = runner.block_tables
        return (
            runner.pcp_manager is None

            and not runner.use_pp
            and getattr(runner, "ubatch_runner", None) is None
            and runner.dcp_size == 1
            and not runner.lora_config
            and runner.adaptive_verification is None
            and runner.fast_prefill is None
            and runner.model_config.rswa_window is None
            and runner.model_state.num_new_sampled_tokens_per_step == 1
            and bt.cp_size == 1
            and not bt.has_sliding_window_groups
            and bt.num_kv_cache_groups > 0
        )

    def prepare(
        self,
        runner: Any,
        scheduler_output: Any,
        batch_req_state: Any,
        batch_desc: Any,
    ) -> tuple[InputBatch, tuple[torch.Tensor, ...], torch.Tensor, dict[str, Any]] | None:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints

        if batch_desc.cg_mode != CUDAGraphMode.FULL or batch_req_state.has_prefill:
            return None
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        q = runner.decode_query_len
        n = len(batch_req_state.req_ids)
        nst = batch_req_state.num_scheduled_tokens
        if batch_req_state.num_tokens != n * q or not bool((nst == q).all()):
            return None
        ndraft = batch_req_state.num_draft_tokens_np
        if q > 1:
            if ndraft is None or not bool((ndraft == q - 1).all()):
                return None
        elif draft_tokens:
            return None
        if batch_req_state.max_seq_len_np is not None:
            return None

        num_reqs_padded = batch_desc.num_reqs or n
        num_tokens_padded = max(n * q, batch_desc.num_tokens)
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
        idx_np = batch_req_state.idx_mapping_np
        self.staging_np[s][:n] = idx_np
        idx = self.idx[s][:n]
        with torch.cuda.stream(self.copy_stream):
            rel = self.released[s]
            if rel is not None:
                self.copy_stream.wait_event(rel)
            idx.copy_(self.staging[s][:n], non_blocking=True)
            self.copied[s].record(self.copy_stream)
        main.wait_event(self.copied[s])
        par = s

        num_bt_rows = max(num_reqs_padded, bt._num_dirty_rows)
        bt._num_dirty_rows = n
        rope = runner.model_state.rope_state if hasattr(runner.model_state, "rope_state") else None
        cu = self.cu[par][: n + 1]
        exp_idx = self.exp_idx[par][: n * q]
        exp_pos = self.exp_pos[par][: n * q]
        logits_indices = self.logits_idx[par][: n * q]
        import vllm.envs as envs

        torch.ops.q36_ops.host_decode_prep(
            idx,
            n,
            q,
            num_bt_rows,
            num_tokens_padded,
            rs.num_computed_tokens.gpu,
            rs.prefill_len.gpu,
            rs.last_sampled_tokens,
            rs.draft_tokens,
            ib.query_start_loc,
            ib.positions,
            ib.seq_lens,
            ib.input_ids,
            ib.is_padding if envs.VLLM_MOE_SKIP_PADDING else None,
            cu,
            exp_idx,
            exp_pos,
            logits_indices,
            bt.block_table_ptrs,
            bt.input_block_table_ptrs,
            bt.block_table_strides,
            bt.num_blocks.gpu,
            bt.block_sizes_tensor,
            bt.slot_mapping_enabled,
            bt.slot_mappings,
            None if rope is None else rope.positions,
            None if rope is None else rope.prefill_positions.gpu,
            None if rope is None else rope.prefill_delta.gpu,
        )
        if self.steps == 0:
            logger.info("q36 fused decode prep engaged (first uniform decode step: %d rows, q=%d)", n, q)
        self.steps += 1

        cu_np = np.arange(0, (n + 1) * q, q, dtype=np.int32)
        qsl_np = np.full(num_reqs_padded + 1, n * q, dtype=np.int32)
        qsl_np[: n + 1] = cu_np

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
            num_tokens=n * q,
            num_tokens_after_padding=num_tokens_padded,
            num_draft_tokens=n * (q - 1),
            num_draft_tokens_per_req=ndraft if q > 1 else None,
            num_admitted_draft_tokens=None,
            query_start_loc=ib.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=qsl_np,
            seq_lens=ib.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_ub),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=False,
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
