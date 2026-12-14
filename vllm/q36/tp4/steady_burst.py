# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import logging
import time
from dataclasses import replace as _dc_replace
from typing import Any

import numpy as np
import torch

from vllm.q36 import flags_r4_burst as FR
from vllm.q36 import flags_r6_burst as FR6
from vllm.q36 import flags_tp4 as FT
from vllm.q36.host_runtime import ensure_ops, event_wait as _q36_ew
from vllm.q36.tp4 import runtime as tp4_rt

logger = logging.getLogger(__name__)

_R6_TIMING = bool(FR6.TIMING)
_R6_STREAM = bool(FR6.STREAM)
_R6_LOG_MAX_B = 8
_R6_POLL_S = 0.0001
_R6_FINE = bool(FR6.STREAM_FINE)
_R6_QUIET_S = 0.001
_R6_FINE_POLL_S = 0.00002
_r6_slack_set = False

def _r6_timer_slack() -> None:

    global _r6_slack_set
    if _r6_slack_set:
        return
    _r6_slack_set = True
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(29, 1000, 0, 0, 0)
    except Exception:  # noqa: BLE001
        logger.warning("q36 r6 burst stream: PR_SET_TIMERSLACK failed; 20-us polls wake late")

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
    line_name = spec.get("line")
    if line_name:

        from vllm.distributed import get_tp_group

        lines = getattr(worker, "_q36_tp_lines", None)
        if lines is None:
            lines = worker._q36_tp_lines = {}
        line = lines.get(line_name)
        if line is None:
            line = lines[line_name] = int(torch.ops.q36_ops.tp4_line_open(line_name))
        tpg = get_tp_group()
        if (int(spec["line_flags"]) & 4) and int(tpg.rank_in_group) == 0:

            torch.ops.q36_ops.tp4_line_log_begin(line, int(spec["burst_id"]), q, order)
        burst_op = functools.partial(
            torch.ops.q36_ops.host_steady_decode_burst_tp,
            line,
            int(tpg.rank_in_group),
            int(tpg.world_size),
            int(spec["burst_id"]),
            int(spec["line_flags"]),
        )
    else:

        burst_op = torch.ops.q36_ops.host_steady_decode_burst
    res = burst_op(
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
    t_cpp_end = time.monotonic() if _R6_TIMING else 0.0
    burst_steps, exit_reason, final_parity, _wait_us, crit_us, launch_us = (int(x) for x in res[:6])
    sync_us = int(res[6]) if len(res) > 6 else 0
    if len(res) > 7 and int(res[7]) != 0:
        logger.error(
            "Q36 TP burst: this rank's sampled tokens / stop decision differ from rank 0's (burst %d, line %s): "
            "the burst ends on all ranks with exit reason 7",
            int(spec["burst_id"]),
            line_name,
        )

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
    if _R6_TIMING:
        return (
            "burst", burst_steps, exit_reason, tok_np, ns_np, final_mro, final_nans, crit_us, launch_us, sync_us,
            t_cpp_end, time.monotonic(),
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
        sync_us,
    )

def _reconcile_np(tok_np: np.ndarray, ns_np: np.ndarray, burst_steps: int, B: int, q: int, k: int):

    s1 = burst_steps - 1
    ns_i = ns_np[:s1]
    mask = np.arange(q)[None, None, :] < ns_i[:, :, None]
    inter_tokens = [tok_np[:s1, r][mask[:, r]].tolist() for r in range(B)]
    inter_ns_sum = [int(x) for x in ns_i.sum(axis=0, dtype=np.int64)]
    acc = np.clip(ns_i.astype(np.int64) - 1, 0, k)
    inter_a_pos = [int((acc > p).sum()) for p in range(k)]
    return (
        inter_tokens,
        inter_ns_sum,
        [k * s1] * B,
        [k * s1] * B,
        [s1 * B] * k,
        [s1 * B] * k,
        inter_a_pos,
    )

def next_step_may_burst(core: Any) -> bool:

    sched = core.scheduler
    so = core.batch_queue[0][1]
    q = int(getattr(sched, "num_spec_tokens", 0) or 0) + 1
    if q < 2:
        return True
    mgrs = sched.kv_cache_manager.coordinator.single_type_managers
    sizes = sorted({int(m.block_size) for m in mgrs})
    if not sizes:
        return True
    max_model_len = int(sched.max_model_len)
    kvb = bool(FT.TP4_ATTN and FT.TP4_ATTN_KV_BOUND)
    nst = so.num_scheduled_tokens
    for req in sched.running:
        nct = int(req.num_computed_tokens)
        inflight = int(nst.get(req.request_id, 0))
        lo = nct - inflight + 1 if inflight > 0 else nct
        may = False
        for b in range(max(lo, int(req.num_prompt_tokens)), nct + 1):
            ub = max_model_len
            for bs in sizes:
                ub = min(ub, ((b // bs) + 1) * bs)
            if kvb:
                ub = min(ub, tp4_rt.attn_kv_bound_bucket(b + q, max_model_len))
            if b + q < ub:
                may = True
                break
        if not may:
            return False
    return True

class _BurstStream:

    __slots__ = ("core", "sched", "req_ids", "line", "burst_id", "steps", "sent", "puts")

    def __init__(self, core: Any, req_ids: list[str], line: int, burst_id: int) -> None:
        self.core = core
        self.sched = core.scheduler
        self.req_ids = req_ids
        self.line = line
        self.burst_id = burst_id
        self.steps = 0
        self.sent: dict[str, list[int]] = {}
        self.puts = 0

    def poll(self) -> bool:
        r = torch.ops.q36_ops.tp4_line_log_read(self.line, self.burst_id, self.steps)
        if not r or r[0] <= self.steps:
            return False
        count, B, q = r[0], r[1], r[2]
        order = r[3:3 + B]
        data = r[3 + B:]
        new: list[list[int]] = [[] for _ in range(B)]
        w = B * (q + 1)
        for st in range(count - self.steps):
            base = st * w
            for row in range(B):
                n = data[base + row]
                if n > 0:
                    t0 = base + B + row * q
                    new[row].extend(data[t0:t0 + n])
        self.steps = count
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs

        by_client: dict[int, list[Any]] = {}
        reqs = self.sched.requests
        for row in range(B):
            toks = new[row]
            if not toks:
                continue
            rid = self.req_ids[order[row]]
            req = reqs.get(rid)
            if req is None or req.is_finished():
                continue
            self.sent.setdefault(rid, []).extend(toks)
            by_client.setdefault(req.client_index, []).append(
                EngineCoreOutput(
                    request_id=rid,
                    new_token_ids=toks,
                    trace_headers=req.trace_headers,
                    num_nans_in_logits=req.num_nans_in_logits,
                )
            )
        for ci, outs in by_client.items():
            eco = EngineCoreOutputs(outputs=outs)
            eco.weight_version = self.core._weight_version
            self.core.output_queue.put_nowait((ci, eco))
            self.puts += 1
        return True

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

    cap = int(FR.TP4_BURST_CAP.get() or 0)
    spec = dict(
        req_ids=req_ids,
        B=B, q=q, k=k,
        max_burst=cap if cap > 0 else min(ctrl.max_burst, 16),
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
    line = int(getattr(ctrl, "tp4_line", 0) or 0)
    if line > 0:

        ctrl.burst_seq += 1
        spec["line"] = ctrl.tp4_line_name
        spec["burst_id"] = ctrl.burst_seq
        spec["line_flags"] = (1 if FR.TP4_WAKE else 0) | (2 if FR.TP4_TOKEN_CHECK else 0)
        if FR.TP4_WAKE:
            torch.ops.q36_ops.tp4_line_clear(line)
            if input_q is not None and not input_q.empty():
                return None, None
    t_rpc0 = time.monotonic() if _R6_TIMING else 0.0
    stream = None
    if _R6_STREAM and line > 0 and B <= _R6_LOG_MAX_B and getattr(core, "output_queue", None) is not None:

        spec["line_flags"] = int(spec["line_flags"]) | 4
        stream = _BurstStream(core, req_ids, line, int(spec["burst_id"]))
        fut = core.model_executor.collective_rpc(
            "q36_tp4_steady_burst", args=(spec,), unique_reply_rank=0, non_block=True
        )
        if _R6_FINE:
            _r6_timer_slack()
            while not fut.poll():
                if stream.poll():
                    time.sleep(_R6_QUIET_S)
                else:
                    time.sleep(_R6_FINE_POLL_S)
        else:
            while not fut.poll():
                if not stream.poll():
                    time.sleep(_R6_POLL_S)
        reply = fut.result()
    else:
        reply = core.model_executor.collective_rpc(
            "q36_tp4_steady_burst", args=(spec,), unique_reply_rank=0
        )
    t_reply = time.monotonic() if _R6_TIMING else 0.0
    if not isinstance(reply, tuple) or reply[0] != "burst":
        return None, (reply[1] if isinstance(reply, tuple) else reply)

    _, burst_steps, exit_reason, tok_np, ns_np, final_mro, final_nans, crit_us, launch_us = reply[:9]
    sync_us = int(reply[9]) if len(reply) > 9 else 0
    if exit_reason == 7:
        st = torch.ops.q36_ops.tp4_line_stats(line) if line > 0 else []
        raise RuntimeError(
            "q36 TP burst: rank divergence (a rank's sampled tokens or stop decision differ from rank 0's; "
            f"burst {spec.get('burst_id')}, step {burst_steps - 1}, line stats {list(st)}, req_ids {req_ids})"
        )
    extra_steps = burst_steps - 1
    if extra_steps > 0:
        core.num_executed_steps += extra_steps
    ctrl.bursts += 1
    ctrl.steps += burst_steps
    ctrl.crit_us += crit_us
    ctrl.launch_us += launch_us
    ctrl.launches += extra_steps
    ctrl.sync_us = getattr(ctrl, "sync_us", 0) + sync_us
    ctrl.exits[exit_reason] = ctrl.exits.get(exit_reason, 0) + 1
    if not ctrl._logged:
        ctrl._logged = True
        logger.info(
            "Q36 TP4 steady-state 4-worker C++ decode burst engaged "
            "(B=%d, burst_steps=%d, exit_reason=%d, crit_us=%.1f, launch_us=%.1f, line=%d, max_burst=%d)",
            B, burst_steps, exit_reason, crit_us / max(1, burst_steps), launch_us / max(1, extra_steps),
            int(line > 0), int(spec["max_burst"]),
        )
    elif line > 0 and ctrl.bursts % 500 == 0:
        logger.info(
            "Q36 TP4 burst telemetry: bursts=%d steps=%d avg_burst=%.2f avg_crit_us=%.1f avg_sync_us=%.2f exits=%s",
            ctrl.bursts, ctrl.steps, ctrl.steps / max(1, ctrl.bursts), ctrl.crit_us / max(1, ctrl.steps),
            ctrl.sync_us / max(1, ctrl.steps), dict(sorted(ctrl.exits.items())),
        )

    core._process_aborts_queue()
    inter_by_req: dict[str, list[int]] = {}
    inter_spec_stats = None
    mro_req_ids = list(final_mro.req_ids)
    if burst_steps > 1 and FR.BURST_NP_RECONCILE:
        (inter_tokens, inter_ns_sum, inter_drafted_sum, inter_verified_sum,
         inter_d_pos, inter_v_pos, inter_a_pos) = _reconcile_np(tok_np, ns_np, burst_steps, B, q, k)
        inter_by_req, inter_spec_stats = sched.reconcile_steady_burst_intermediate(
            mro_req_ids, inter_tokens, inter_ns_sum, inter_drafted_sum, inter_verified_sum,
            (burst_steps - 1) * B, inter_d_pos, inter_v_pos, inter_a_pos,
        )
    elif burst_steps > 1:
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

    t_recon = time.monotonic() if _R6_TIMING else 0.0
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

    if stream is not None and stream.sent:

        for rid, sent in stream.sent.items():
            full = inter_by_req.get(rid)
            if full is None:
                continue
            n = len(sent)
            if full[:n] != sent:
                ctrl.r6_stream_mismatch = getattr(ctrl, "r6_stream_mismatch", 0) + 1
                logger.error(
                    "q36 r6 burst stream: streamed tokens of %s differ from the burst's reconcile (burst %d, %d "
                    "streamed, %d total)", rid, int(spec.get("burst_id", 0)), n, len(full),
                )
            inter_by_req[rid] = full[n:]
        ctrl.r6_stream_puts = getattr(ctrl, "r6_stream_puts", 0) + stream.puts
        ctrl.r6_stream_bursts = getattr(ctrl, "r6_stream_bursts", 0) + 1
        if ctrl.r6_stream_bursts in (1, 100) or ctrl.r6_stream_bursts % 5000 == 0:
            logger.info(
                "q36 r6 burst stream: %d bursts streamed, %d output puts during bursts, %d mismatches",
                ctrl.r6_stream_bursts, ctrl.r6_stream_puts, getattr(ctrl, "r6_stream_mismatch", 0),
            )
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
    if _R6_TIMING and len(reply) > 11:
        ctrl._r6_timing = (
            spec.get("burst_id", 0), B, burst_steps, exit_reason, int(ns_np[:burst_steps].sum()),
            t_rpc0, float(reply[10]), float(reply[11]), t_reply, t_recon, time.monotonic(),
        )
    return engine_core_outputs, None

def r6_log_timing(ctrl: Any) -> None:

    t = getattr(ctrl, "_r6_timing", None)
    if t is None:
        return
    ctrl._r6_timing = None
    t_put, u_put = time.monotonic(), time.time()
    bid, B, steps, ex, ntok, t0, tc, tw, tr, trc, tu = t
    us = lambda a, b: (b - a) * 1e6  # noqa: E731
    logger.info(
        "q36 r6 timing: burst %d B %d steps %d exit %d tok %d | rpc->cpp_end %.0f cpp_end->w_end %.0f "
        "w_end->reply %.0f reply->recon %.0f recon->upd %.0f upd->put %.0f | cpp_end->put %.0f us put_unix %.6f",
        bid, B, steps, ex, ntok, us(t0, tc), us(tc, tw), us(tw, tr), us(tr, trc), us(trc, tu), us(tu, t_put),
        us(tc, t_put), u_put,
    )
