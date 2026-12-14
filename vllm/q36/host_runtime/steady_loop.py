# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from vllm.q36.flags_host_runtime import (
    EARLY_VERIFY_SHM,
    SPIN_WAIT_US,
    STEADY_DECODE_LOOP,
    STEADY_DECODE_MAX_BURST,
)
from vllm.q36.host_runtime import ensure_ops
from vllm.q36.host_runtime import event_wait as _q36_ew
from vllm.v1.engine import EarlyVerifyShmConfig

logger = logging.getLogger(__name__)

from vllm.q36.flags_r4_burst import STEADY_DRY as _R4_STEADY_DRY_FLAG  # noqa: E402
from vllm.q36.flags_r5_steady import STEADY_PREP as _R5_STEADY_PREP_FLAG  # noqa: E402

_R4_STEADY_DRY = bool(_R4_STEADY_DRY_FLAG)
_R5_STEADY_PREP = bool(_R5_STEADY_PREP_FLAG)

def loop_mode() -> int:
    return int(STEADY_DECODE_LOOP.get() or 0)

def shm_enabled() -> bool:
    return bool(EARLY_VERIFY_SHM)

class SteadyLoopController:

    def __init__(self, core: Any, engine_index: int) -> None:
        ensure_ops()
        self.core = core
        self.mode = loop_mode()
        self.max_burst = max(1, int(STEADY_DECODE_MAX_BURST.get() or 128))
        self.use_shm = shm_enabled()
        us = int(SPIN_WAIT_US.get() or 0)
        self.spin_us = us if us > 0 else -1

        self.shm_handle: int = int(
            torch.ops.q36_ops.early_shm_create(int(engine_index), bool(self.use_shm))
        )
        self._engine_index = int(engine_index)
        self._closed = False

        self.tp4_line: int = 0
        self.tp4_line_name: str = ""
        self.burst_seq = 0
        from vllm.q36 import flags_r4_burst as _fr
        from vllm.q36 import flags_tp4 as _ft4

        tp_size = int(core.vllm_config.parallel_config.tensor_parallel_size)
        if (_fr.TP4_WAKE or _fr.TP4_TOKEN_CHECK) and _ft4.TP4_STEADY_BURST and tp_size > 1:
            self.tp4_line = int(torch.ops.q36_ops.tp4_line_create())
            self.tp4_line_name = str(torch.ops.q36_ops.tp4_line_name(self.tp4_line))
            logger.info(
                "Q36 TP burst line %s (wake=%d, token_check=%d, cap=%d)",
                self.tp4_line_name,
                int(bool(_fr.TP4_WAKE)),
                int(bool(_fr.TP4_TOKEN_CHECK)),
                int(_fr.TP4_BURST_CAP.get() or 0),
            )
        self.sync_us = 0

        self._out_tokens: torch.Tensor | None = None
        self._out_ns: torch.Tensor | None = None

        self.bursts = 0
        self.steps = 0
        self.crit_us = 0
        self.launch_us = 0
        self.declines: dict[str, int] = {}
        self._decline_total = 0
        self.launches = 0
        self.exits: dict[int, int] = {}
        self._logged = False

    def ready_config(self) -> EarlyVerifyShmConfig | None:
        if not self.use_shm or self._closed or self.shm_handle <= 0:
            return None
        stats = torch.ops.q36_ops.early_shm_stats(self.shm_handle)
        if not stats or stats[0] == 0:
            return None
        name = str(torch.ops.q36_ops.early_shm_name(self.shm_handle))
        if not name:
            return None
        return EarlyVerifyShmConfig(
            shm_name=name,
            engine_index=self._engine_index,
            ring_capacity=int(stats[1]),
            entry_size=int(stats[2]),
            version=int(stats[3]),
        )

    def signal_py_wake(self) -> None:
        if not self._closed and self.shm_handle > 0:
            torch.ops.q36_ops.early_shm_signal_py_wake(self.shm_handle)
        if self.tp4_line > 0:
            torch.ops.q36_ops.tp4_line_wake(self.tp4_line)

    def close(self) -> None:
        if not self._closed and self.shm_handle > 0:
            self._closed = True
            torch.ops.q36_ops.early_shm_close(self.shm_handle)
            self.shm_handle = 0
        if self.tp4_line > 0:
            line, self.tp4_line = self.tp4_line, 0
            torch.ops.q36_ops.tp4_line_close(line)

    def _get_runner(self) -> Any:
        worker = getattr(self.core.model_executor, "driver_worker", None)
        if worker is None:
            return None
        return getattr(worker, "model_runner", None)

    def _decline(self, reason: str) -> None:
        self.declines[reason] = self.declines.get(reason, 0) + 1
        self._decline_total += 1
        if self._decline_total in (50, 500) or (self._decline_total % 2000 == 0):
            logger.info("Q36 steady-burst declines (n=%d): %s", self._decline_total, self.declines)

    def should_drain_for_burst(self) -> bool:

        core = self.core
        sched = core.scheduler
        if sched.waiting or not sched.running:
            return False
        input_q = getattr(core, "input_queue", None)
        if input_q is not None and not input_q.empty():
            return False
        if not core.aborts_queue.empty():
            return False
        for req in sched.running:
            if req.num_computed_tokens < req.num_prompt_tokens:
                return False
        return True

    @torch.inference_mode()
    def maybe_run_burst(
        self,
        scheduler_output: Any,
        step0_async_output: Any,
    ) -> dict[int, Any] | None:

        if self.mode <= 0 or self._closed:
            return None

        core = self.core
        sched = core.scheduler

        if sched.waiting:
            return None
        input_q = getattr(core, "input_queue", None)
        if input_q is not None and not input_q.empty():
            return None
        if not core.aborts_queue.empty():
            return None
        if (
            scheduler_output.scheduled_new_reqs
            or scheduler_output.total_num_scheduled_tokens <= 0
            or scheduler_output.pending_structured_output_tokens
            or scheduler_output.has_structured_output_requests
        ):
            return None
        k = int(getattr(scheduler_output, "num_spec_tokens_to_schedule", 0) or 0)
        if k < 1:
            return None

        runner = self._get_runner()
        if runner is None:
            return None
        ws = getattr(runner, "q36_ws", None)
        if ws is None:
            return None
        entry0_live = getattr(ws, "last_replayed_entry", None)
        live_idx_np = getattr(ws, "last_replayed_idx_np", None)
        if entry0_live is None or live_idx_np is None:
            self._decline("no_ws_replay")
            return None

        ws.last_replayed_entry = None
        ws.last_replayed_idx_np = None
        if _R4_STEADY_DRY:
            self._decline("dry")
            return None

        if step0_async_output is None or getattr(step0_async_output, "copy_event", None) is not entry0_live.event:
            self._decline("event_mismatch")
            return None

        key = entry0_live.key
        from dataclasses import replace as _dc_replace

        sib_key = _dc_replace(key, parity=key.parity ^ 1)
        sib_entry = ws.entries.get(sib_key)
        if sib_entry is None:
            self._decline("no_sibling_parity")
            return None

        entries = [None, None]
        entries[key.parity] = entry0_live
        entries[sib_key.parity] = sib_entry
        e0, e1 = entries[0], entries[1]
        assert e0 is not None and e1 is not None
        if not (hasattr(e0.graph, "raw_cuda_graph_exec") and hasattr(e1.graph, "raw_cuda_graph_exec")):
            self._decline("no_raw_graph_exec")
            return None
        gexec0 = int(e0.graph.raw_cuda_graph_exec())
        gexec1 = int(e1.graph.raw_cuda_graph_exec())
        ev0 = _q36_ew.handle(e0.event)
        ev1 = _q36_ew.handle(e1.event)
        if gexec0 == 0 or gexec1 == 0 or ev0 == 0 or ev1 == 0:
            self._decline("null_handle")
            return None

        kvo = getattr(step0_async_output.model_runner_output, "kv_connector_output", None)
        if kvo is not None and (
            getattr(kvo, "finished_sending", None)
            or getattr(kvo, "finished_recving", None)
            or getattr(kvo, "invalid_block_ids", None)
        ):
            self._decline("kv_connector_pending")
            return None

        req_ids: list[str] = list(step0_async_output.model_runner_output.req_ids)
        B = len(req_ids)
        q = k + 1
        if B == 0 or B != key.num_reqs or q > 8:
            return None

        eos_list: list[int] = []
        ign_eos_list: list[int] = []
        stop_ids_flat: list[int] = []
        stop_offsets: list[int] = [0]
        max_tok_list: list[int] = []
        cur_out_list: list[int] = []
        cur_comp_list: list[int] = []
        safe_ub_list: list[int] = []
        allow_shm_list: list[int] = []
        rid_bytes = bytearray()
        rid_offsets: list[int] = [0]

        kv_mgr = sched.kv_cache_manager
        max_model_len = int(sched.max_model_len)
        for req_id in req_ids:
            req = sched.requests.get(req_id)
            if req is None or req.is_finished():
                return None
            sp = req.sampling_params
            if sp is None or sp.logprobs is not None or sp.prompt_logprobs is not None:
                return None
            if sp.stop:

                pass

            base_comp = int(req.num_computed_tokens) - int(scheduler_output.num_scheduled_tokens.get(req_id, q))
            su = kv_mgr.get_steady_decode_upper_bound(req, base_comp)
            if su is None or base_comp + q >= su:
                self._decline("no_safe_bound" if su is None else "near_boundary")
                return None
            b_rid = req_id.encode("utf-8")
            if len(b_rid) > 136:
                return None
            rid_bytes.extend(b_rid)
            rid_offsets.append(len(rid_bytes))
            eos_id = getattr(sp, "eos_token_id", None)
            if eos_id is None:
                eos_id = getattr(req, "eos_token_id", None)
            eos_list.append(int(eos_id) if eos_id is not None else -1)
            ign_eos_list.append(1 if sp.ignore_eos else 0)
            st = getattr(sp, "stop_token_ids_set", None) or getattr(sp, "stop_token_ids", None) or ()
            for tid in st:
                stop_ids_flat.append(int(tid))
            stop_offsets.append(len(stop_ids_flat))
            max_tok_list.append(int(req.max_tokens) if req.max_tokens is not None else 0)
            cur_out_list.append(int(req.num_output_tokens))
            cur_comp_list.append(base_comp)
            safe_ub_list.append(int(su))
            allow_shm_list.append(1 if self.use_shm else 0)

        from vllm.q36.launch_graph.whole_step import _COPY_FIELDS, _UvaTracker

        if _UvaTracker.sync(sib_entry.uva):
            ws.counts["uva_syncs"] += 1
        live_ib = entry0_live.input_batch
        cap_sib = sib_entry.input_batch
        for name in _COPY_FIELDS:
            src, dst = getattr(live_ib, name), getattr(cap_sib, name)
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src, non_blocking=True)

        s0_t = torch.from_numpy(e0.async_output.sampled_token_ids)
        s1_t = torch.from_numpy(e1.async_output.sampled_token_ids)
        ns0_t = torch.from_numpy(e0.async_output.num_sampled_tokens_np)
        ns1_t = torch.from_numpy(e1.async_output.num_sampled_tokens_np)
        nan0_t = torch.from_numpy(e0.async_output.num_nans) if e0.async_output.num_nans is not None else None
        nan1_t = torch.from_numpy(e1.async_output.num_nans) if e1.async_output.num_nans is not None else None

        mb = self.max_burst
        if (
            self._out_tokens is None
            or self._out_tokens.shape[0] < mb
            or self._out_tokens.shape[1] != B
            or self._out_tokens.shape[2] != q
        ):
            self._out_tokens = torch.empty((mb, B, q), dtype=torch.int32)
            self._out_ns = torch.empty((mb, B), dtype=torch.int32)
        out_tokens = self._out_tokens
        out_ns = self._out_ns

        torch.ops.q36_ops.early_shm_clear_wakes(self.shm_handle)
        if input_q is not None and not input_q.empty():
            return None

        bt = runner.block_tables
        ib = runner.input_buffers
        rs = runner.req_states
        rope = getattr(runner.model_state, "rope_state", None)

        if _R5_STEADY_PREP:

            import vllm.envs as _envs
            from vllm.q36.host_runtime.graph_prep import common_args

            torch.ops.q36_ops.host_steady_burst_prep(
                *common_args(runner, B, np.asarray(live_idx_np)),
                e0.input_batch.idx_mapping,
                e0.input_batch.expanded_idx_mapping,
                e1.input_batch.idx_mapping,
                e1.input_batch.expanded_idx_mapping,
                bool(getattr(runner, "_q36_decode_longest", False)) or bool(_envs.VLLM_Q36_ATTN_KV_LEN_ORDER),
            )

        rid_u8 = torch.frombuffer(rid_bytes, dtype=torch.uint8) if rid_bytes else torch.empty(0, dtype=torch.uint8)
        cur_out_t = torch.tensor(cur_out_list, dtype=torch.int32)
        cur_comp_t = torch.tensor(cur_comp_list, dtype=torch.int32)

        res = torch.ops.q36_ops.host_steady_decode_burst(
            self.shm_handle,
            mb,
            int(key.parity),
            self.spin_us,
            gexec0,
            gexec1,
            ev0,
            ev1,
            s0_t,
            s1_t,
            ns0_t,
            ns1_t,
            nan0_t,
            nan1_t,
            rid_u8,
            torch.tensor(rid_offsets, dtype=torch.int32),
            torch.tensor(eos_list, dtype=torch.int32),
            torch.tensor(ign_eos_list, dtype=torch.int8),
            torch.tensor(stop_ids_flat, dtype=torch.int32) if stop_ids_flat else torch.empty(0, dtype=torch.int32),
            torch.tensor(stop_offsets, dtype=torch.int32),
            torch.tensor(max_tok_list, dtype=torch.int32),
            cur_out_t,
            cur_comp_t,
            torch.tensor(safe_ub_list, dtype=torch.int32),
            max_model_len,
            torch.tensor(allow_shm_list, dtype=torch.int8),
            out_tokens,
            out_ns,
            live_ib.idx_mapping[:B],
            q,
            rs.num_computed_tokens.gpu,
            rs.prefill_len.gpu,
            rs.last_sampled_tokens,
            rs.draft_tokens,
            ib.positions,
            ib.seq_lens,
            ib.input_ids,
            bt.block_table_ptrs,
            bt.block_table_strides,
            bt.block_sizes_tensor,
            bt.slot_mapping_enabled,
            bt.slot_mappings,
            None if rope is None else rope.positions,
            None if rope is None else rope.prefill_positions.gpu,
            None if rope is None else rope.prefill_delta.gpu,
        )
        burst_steps, exit_reason, final_parity, _wait_us, crit_us, launch_us = (int(x) for x in res)

        ws.parity = final_parity ^ 1
        extra_steps = burst_steps - 1
        if extra_steps > 0:
            ws.counts["replays"] += extra_steps
            ws.counts["serving_replays"] += extra_steps
            core.num_executed_steps += extra_steps

        cur_comp_np = cur_comp_t.numpy()
        idx_np = live_idx_np[:B]
        rs.num_computed_tokens_np[idx_np] = cur_comp_np
        if runner.speculator is not None:
            if _R5_STEADY_PREP:

                before_last = cur_comp_np - out_ns[burst_steps - 1].numpy()
                runner.speculator.draft_max_seq_len = min(
                    int(before_last.max()) + q + k,
                    runner.speculator.max_model_len,
                )
            else:
                runner.speculator.draft_max_seq_len = min(
                    int(cur_comp_np.max()) + q + k,
                    runner.speculator.max_model_len,
                )

        self.bursts += 1
        self.steps += burst_steps
        self.crit_us += crit_us
        self.launch_us += launch_us
        self.launches += extra_steps
        self.exits[exit_reason] = self.exits.get(exit_reason, 0) + 1
        if not self._logged:
            self._logged = True
            st = torch.ops.q36_ops.early_shm_stats(self.shm_handle)
            logger.info(
                "Q36 steady-state C++ decode burst loop engaged "
                "(STEADY_DECODE_LOOP_ENGAGED=1, B=%d, burst_steps=%d, exit_reason=%d, "
                "crit_us=%.1f, launch_us=%.1f, early_shm=%d)",
                B,
                burst_steps,
                exit_reason,
                crit_us / max(1, burst_steps),
                launch_us / max(1, extra_steps),
                int(st[0] if st else 0),
            )
        elif self.bursts % 500 == 0:
            st = torch.ops.q36_ops.early_shm_stats(self.shm_handle)
            logger.info(
                "Q36 steady-burst telemetry: bursts=%d steps=%d avg_burst=%.2f "
                "avg_crit_us=%.1f avg_launch_us=%.1f exits=%s shm_tail=%d shm_drop=%d",
                self.bursts,
                self.steps,
                self.steps / max(1, self.bursts),
                self.crit_us / max(1, self.steps),
                self.launch_us / max(1, self.launches),
                self.exits,
                int(st[4] if st else 0),
                int(st[5] if st else 0),
            )

        tok_np = out_tokens[:burst_steps].numpy()
        ns_np = out_ns[:burst_steps].numpy()

        core._process_aborts_queue()
        inter_by_req: dict[str, list[int]] = {}
        inter_spec_stats = None
        if burst_steps > 1:
            inter_tokens: list[list[int]] = [[] for _ in range(B)]
            inter_ns_sum: list[int] = [0] * B
            inter_drafted_sum: list[int] = [0] * B
            inter_verified_sum: list[int] = [0] * B
            inter_d_pos = [0] * k
            inter_v_pos = [0] * k
            inter_a_pos = [0] * k
            for s in range(burst_steps - 1):
                for r in range(B):
                    ns = int(ns_np[s, r])
                    inter_ns_sum[r] += ns
                    if ns > 0:
                        inter_tokens[r].extend(tok_np[s, r, :ns].tolist())
                    inter_drafted_sum[r] += k
                    inter_verified_sum[r] += k
                    acc = max(0, min(k, ns - 1))
                    for p in range(k):
                        inter_d_pos[p] += 1
                        inter_v_pos[p] += 1
                        if p < acc:
                            inter_a_pos[p] += 1
            inter_by_req, inter_spec_stats = sched.reconcile_steady_burst_intermediate(
                req_ids,
                inter_tokens,
                inter_ns_sum,
                inter_drafted_sum,
                inter_verified_sum,
                (burst_steps - 1) * B,
                inter_d_pos,
                inter_v_pos,
                inter_a_pos,
            )

        final_entry = entries[final_parity]
        assert final_entry is not None
        final_mro = step0_async_output.model_runner_output
        if step0_async_output.take_kv_transfer_results is not None:
            step0_async_output.take_kv_transfer_results(final_mro)
        final_tokens: list[list[int]] = []
        for r in range(B):
            ns = int(ns_np[burst_steps - 1, r])
            final_tokens.append(tok_np[burst_steps - 1, r, :ns].tolist() if ns > 0 else [])
        final_mro.sampled_token_ids = final_tokens
        final_mro.num_drafted_tokens_per_req = [k] * B
        final_mro.num_verified_tokens_per_req = [k] * B
        if final_entry.async_output.num_nans is not None:
            final_mro.num_nans_in_logits = dict(zip(req_ids, final_entry.async_output.num_nans.tolist()))

        iteration_details = core._untimed_iteration_details(scheduler_output)
        engine_core_outputs = sched.update_from_output(scheduler_output, final_mro)
        if inter_by_req:
            for eco in engine_core_outputs.values():
                for out in eco.outputs:
                    prefix = inter_by_req.pop(out.request_id, None)
                    if prefix:
                        out.new_token_ids = prefix + out.new_token_ids
        if inter_spec_stats is not None:
            for eco in engine_core_outputs.values():
                if eco.scheduler_stats is not None:
                    sstats = eco.scheduler_stats.spec_decoding_stats
                    if sstats is None:
                        eco.scheduler_stats.spec_decoding_stats = inter_spec_stats
                    else:
                        sstats.num_drafts += inter_spec_stats.num_drafts
                        sstats.num_draft_tokens += inter_spec_stats.num_draft_tokens
                        sstats.num_verified_tokens += inter_spec_stats.num_verified_tokens
                        sstats.num_accepted_tokens += inter_spec_stats.num_accepted_tokens
                        for i in range(
                            min(
                                len(sstats.num_accepted_tokens_per_pos),
                                len(inter_spec_stats.num_accepted_tokens_per_pos),
                            )
                        ):
                            sstats.num_draft_tokens_per_pos[i] += inter_spec_stats.num_draft_tokens_per_pos[i]
                            sstats.num_verified_tokens_per_pos[i] += inter_spec_stats.num_verified_tokens_per_pos[i]
                            sstats.num_accepted_tokens_per_pos[i] += inter_spec_stats.num_accepted_tokens_per_pos[i]
                    break
        core._attach_iteration_details(engine_core_outputs, iteration_details)
        core._attach_weight_version(engine_core_outputs)
        return engine_core_outputs
