# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import replace as _dc_replace
from typing import Any

import numpy as np
import torch

from vllm.q36 import flags_tp4 as FT
from vllm.q36.host_runtime import ensure_ops, event_wait as _q36_ew
from vllm.q36.tp4 import runtime as tp4_rt

logger = logging.getLogger(__name__)

def enabled_in_core(core: Any) -> bool:
    if not FT.TP4_STEADY_BURST:
        return False
    if getattr(core.model_executor, "driver_worker", None) is not None:
        return False
    return core.vllm_config.parallel_config.tensor_parallel_size == 4

def worker_run_burst(worker: Any, spec: dict[str, Any]) -> Any:

    ensure_ops()
    runner = worker.model_runner
    step0_out = runner.sample_tokens(None)

    ws = getattr(runner, "q36_ws", None)
    entry0_live = getattr(ws, "last_replayed_entry", None) if ws is not None else None
    live_idx_np = getattr(ws, "last_replayed_idx_np", None) if ws is not None else None
    if ws is not None:
        ws.last_replayed_entry = None
        ws.last_replayed_idx_np = None

    def _fallback():
        if hasattr(step0_out, "get_output"):
            return ("fallback", step0_out.get_output())
        return ("fallback", step0_out)

    if (
        ws is None
        or entry0_live is None
        or live_idx_np is None
        or step0_out is None
        or getattr(step0_out, "copy_event", None) is not entry0_live.event
    ):
        return _fallback()

    key = entry0_live.key
    sib_key = _dc_replace(key, parity=key.parity ^ 1)
    sib_entry = ws.entries.get(sib_key)
    if sib_entry is None:
        return _fallback()

    entries = [None, None]
    entries[key.parity] = entry0_live
    entries[sib_key.parity] = sib_entry
    e0, e1 = entries[0], entries[1]
    assert e0 is not None and e1 is not None
    if not (hasattr(e0.graph, "raw_cuda_graph_exec") and hasattr(e1.graph, "raw_cuda_graph_exec")):
        return _fallback()
    gexec0 = int(e0.graph.raw_cuda_graph_exec())
    gexec1 = int(e1.graph.raw_cuda_graph_exec())
    ev0 = _q36_ew.handle(e0.event)
    ev1 = _q36_ew.handle(e1.event)
    if gexec0 == 0 or gexec1 == 0 or ev0 == 0 or ev1 == 0:
        return _fallback()

    B = int(spec["B"])
    q = int(spec["q"])
    k = int(spec["k"])
    if B != key.num_reqs or q > 8:
        return _fallback()
    mro_ids = list(step0_out.model_runner_output.req_ids)
    spec_ids = spec["req_ids"]
    if len(mro_ids) != B:
        return _fallback()
    pos_map = {rid: i for i, rid in enumerate(spec_ids)}
    try:
        order = [pos_map[rid] for rid in mro_ids]
    except KeyError:
        return _fallback()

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

    mb = int(spec["max_burst"])
    out_tokens = getattr(worker, "_q36_tp4_out_tokens", None)
    out_ns = getattr(worker, "_q36_tp4_out_ns", None)
    if out_tokens is None or out_tokens.shape[0] < mb or out_tokens.shape[1] != B or out_tokens.shape[2] != q:
        out_tokens = torch.empty((mb, B, q), dtype=torch.int32)
        out_ns = torch.empty((mb, B), dtype=torch.int32)
        worker._q36_tp4_out_tokens = out_tokens
        worker._q36_tp4_out_ns = out_ns

    bt = runner.block_tables
    ib = runner.input_buffers
    rs = runner.req_states
    rope = getattr(runner.model_state, "rope_state", None)

    eos_ord = [spec["eos_list"][i] for i in order]
    ign_ord = [spec["ign_eos_list"][i] for i in order]
    stop_flat_l: list[int] = []
    stop_off_l: list[int] = [0]
    for i in order:
        stop_flat_l.extend(spec["stop_ids_per_req"][i])
        stop_off_l.append(len(stop_flat_l))
    max_tok_ord = [spec["max_tok_list"][i] for i in order]
    cur_out_t = torch.tensor([spec["cur_out_list"][i] for i in order], dtype=torch.int32)
    cur_comp_t = torch.tensor([spec["cur_comp_list"][i] for i in order], dtype=torch.int32)
    safe_ub_ord = [spec["safe_ub_list"][i] for i in order]
    rid_u8 = torch.empty(0, dtype=torch.uint8)
    rid_off = torch.zeros(B + 1, dtype=torch.int32)
    stop_flat = torch.tensor(stop_flat_l, dtype=torch.int32) if stop_flat_l else torch.empty(0, dtype=torch.int32)

    res = torch.ops.q36_ops.host_steady_decode_burst(
        0,
        mb,
        int(key.parity),
        int(spec["spin_us"]),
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
        rid_off,
        torch.tensor(eos_ord, dtype=torch.int32),
        torch.tensor(ign_ord, dtype=torch.int8),
        stop_flat,
        torch.tensor(stop_off_l, dtype=torch.int32),
        torch.tensor(max_tok_ord, dtype=torch.int32),
        cur_out_t,
        cur_comp_t,
        torch.tensor(safe_ub_ord, dtype=torch.int32),
        int(spec["max_model_len"]),
        torch.zeros(B, dtype=torch.int8),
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
    cur_comp_np = cur_comp_t.numpy()
    idx_np = live_idx_np[:B]
    rs.num_computed_tokens_np[idx_np] = cur_comp_np
    if runner.speculator is not None:
        runner.speculator.draft_max_seq_len = min(
            int(cur_comp_np.max()) + q + k,
            runner.speculator.max_model_len,
        )

    final_entry = entries[final_parity]
    assert final_entry is not None
    final_mro = step0_out.model_runner_output
    if step0_out.take_kv_transfer_results is not None:
        step0_out.take_kv_transfer_results(final_mro)
    tok_np = out_tokens[:burst_steps].numpy().copy()
    ns_np = out_ns[:burst_steps].numpy().copy()
    final_nans = (
        final_entry.async_output.num_nans.tolist()
        if final_entry.async_output.num_nans is not None
        else None
    )
    return (
        "burst",
        burst_steps,
        exit_reason,
        tok_np,
        ns_np,
        final_mro,
        final_nans,
        crit_us,
        launch_us,
    )

def maybe_run_tp4_burst(
    ctrl: Any,
    scheduler_output: Any,
    grammar_output: Any,
) -> tuple[dict[int, Any] | None, Any | None]:

    if grammar_output is not None or not enabled_in_core(ctrl.core):
        return None, None
    core = ctrl.core
    sched = core.scheduler
    if sched.waiting:
        return None, None
    input_q = getattr(core, "input_queue", None)
    if input_q is not None and not input_q.empty():
        return None, None
    if not core.aborts_queue.empty():
        return None, None
    if (
        scheduler_output.scheduled_new_reqs
        or scheduler_output.total_num_scheduled_tokens <= 0
        or scheduler_output.pending_structured_output_tokens
        or scheduler_output.has_structured_output_requests
    ):
        return None, None
    k = int(getattr(scheduler_output, "num_spec_tokens_to_schedule", 0) or 0)
    if k < 1:
        return None, None
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is None or not cached.req_ids:
        return None, None
    req_ids = list(cached.req_ids)
    B = len(req_ids)
    q = k + 1
    if B == 0 or q > 8 or scheduler_output.total_num_scheduled_tokens != B * q:
        return None, None

    kv_mgr = sched.kv_cache_manager
    max_model_len = int(sched.max_model_len)
    eos_list, ign_eos_list, stop_ids_per_req = [], [], []
    max_tok_list, cur_out_list, cur_comp_list, safe_ub_list = [], [], [], []
    for req_id in req_ids:
        req = sched.requests.get(req_id)
        if req is None or req.is_finished():
            return None, None
        sp = req.sampling_params
        if sp is None or sp.logprobs is not None or sp.prompt_logprobs is not None:
            return None, None
        base_comp = int(req.num_computed_tokens) - int(scheduler_output.num_scheduled_tokens.get(req_id, q))
        su = kv_mgr.get_steady_decode_upper_bound(req, base_comp)
        if su is None:
            return None, None
        if FT.TP4_ATTN and FT.TP4_ATTN_KV_BOUND:
            su = min(int(su), tp4_rt.attn_kv_bound_bucket(base_comp + q, max_model_len))
        if base_comp + q >= su:
            return None, None
        eos_id = getattr(sp, "eos_token_id", None)
        if eos_id is None:
            eos_id = getattr(req, "eos_token_id", None)
        eos_list.append(int(eos_id) if eos_id is not None else -1)
        ign_eos_list.append(1 if sp.ignore_eos else 0)
        st = getattr(sp, "stop_token_ids_set", None) or getattr(sp, "stop_token_ids", None) or ()
        stop_ids_per_req.append([int(tid) for tid in st])
        max_tok_list.append(int(req.max_tokens) if req.max_tokens is not None else 0)
        cur_out_list.append(int(req.num_output_tokens))
        cur_comp_list.append(base_comp)
        safe_ub_list.append(int(su))

    spec = dict(
        req_ids=req_ids,
        B=B, q=q, k=k,
        max_burst=min(ctrl.max_burst, 16),
        spin_us=ctrl.spin_us,
        max_model_len=max_model_len,
        eos_list=eos_list,
        ign_eos_list=ign_eos_list,
        stop_ids_per_req=stop_ids_per_req,
        max_tok_list=max_tok_list,
        cur_out_list=cur_out_list,
        cur_comp_list=cur_comp_list,
        safe_ub_list=safe_ub_list,
    )
    reply = core.model_executor.collective_rpc(
        "q36_tp4_steady_burst", args=(spec,), unique_reply_rank=0
    )
    if not isinstance(reply, tuple) or reply[0] != "burst":
        return None, (reply[1] if isinstance(reply, tuple) else reply)

    _, burst_steps, exit_reason, tok_np, ns_np, final_mro, final_nans, crit_us, launch_us = reply
    extra_steps = burst_steps - 1
    if extra_steps > 0:
        core.num_executed_steps += extra_steps
    ctrl.bursts += 1
    ctrl.steps += burst_steps
    ctrl.crit_us += crit_us
    ctrl.launch_us += launch_us
    ctrl.launches += extra_steps
    ctrl.exits[exit_reason] = ctrl.exits.get(exit_reason, 0) + 1
    if not ctrl._logged:
        ctrl._logged = True
        logger.info(
            "Q36 TP4 steady-state 4-worker C++ decode burst engaged "
            "(B=%d, burst_steps=%d, exit_reason=%d, crit_us=%.1f, launch_us=%.1f)",
            B, burst_steps, exit_reason, crit_us / max(1, burst_steps), launch_us / max(1, extra_steps),
        )

    core._process_aborts_queue()
    inter_by_req: dict[str, list[int]] = {}
    inter_spec_stats = None
    mro_req_ids = list(final_mro.req_ids)
    if burst_steps > 1:
        inter_tokens: list[list[int]] = [[] for _ in range(B)]
        inter_ns_sum = [0] * B
        inter_drafted_sum = [0] * B
        inter_verified_sum = [0] * B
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
            mro_req_ids, inter_tokens, inter_ns_sum, inter_drafted_sum, inter_verified_sum,
            (burst_steps - 1) * B, inter_d_pos, inter_v_pos, inter_a_pos,
        )

    final_tokens = [
        tok_np[burst_steps - 1, r, : int(ns_np[burst_steps - 1, r])].tolist()
        if int(ns_np[burst_steps - 1, r]) > 0 else []
        for r in range(B)
    ]
    final_mro.sampled_token_ids = final_tokens
    final_mro.num_drafted_tokens_per_req = [k] * B
    final_mro.num_verified_tokens_per_req = [k] * B
    if final_nans is not None:
        final_mro.num_nans_in_logits = dict(zip(mro_req_ids, final_nans))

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
                    for i in range(min(len(sstats.num_accepted_tokens_per_pos), len(inter_spec_stats.num_accepted_tokens_per_pos))):
                        sstats.num_draft_tokens_per_pos[i] += inter_spec_stats.num_draft_tokens_per_pos[i]
                        sstats.num_verified_tokens_per_pos[i] += inter_spec_stats.num_verified_tokens_per_pos[i]
                        sstats.num_accepted_tokens_per_pos[i] += inter_spec_stats.num_accepted_tokens_per_pos[i]
                break
    core._attach_iteration_details(engine_core_outputs, iteration_details)
    core._attach_weight_version(engine_core_outputs)
    return engine_core_outputs, None
