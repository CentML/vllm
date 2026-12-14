# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import time
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.q36.flags_launch_graph import (
    EARLY_RESULT,
    GRAPH_MAX_GRAPHS,
    GRAPH_NO_LAZY_CAPTURE,
    GRAPH_PRECAPTURE,
    GRAPH_PRECAPTURE_EQUAL_MAX_B,
    GRAPH_PRECAPTURE_MAX_B,
    GRAPH_SINGLE_STEP,
    GRAPH_TIMING,
    GRAPH_VERIFY,
    WHOLE_STEP_GRAPH,
)
from vllm.q36.flags_r5_steady import GRAPH_PREP as _R5_GRAPH_PREP_FLAG
from vllm.q36.flags_r5_steady import STEP_DIFF as _R5_STEP_DIFF_FLAG
from vllm.q36.host_runtime import step_diff as _step_diff

logger = init_logger(__name__)
_R5_STEP_DIFF = bool(_R5_STEP_DIFF_FLAG.get())
_R5_GRAPH_PREP = bool(_R5_GRAPH_PREP_FLAG.get())

STATS_LOG_INTERVAL_S = 30.0

_ACTIVE: WholeStepGraphs | None = None

_KEY_PROVIDERS: list[tuple[str, Callable[[Any, Any], Hashable]]] = []
_PRECAPTURE_LENGTHS: list[Callable[[int], list[list[int]]]] = []

def enabled() -> bool:
    return bool(WHOLE_STEP_GRAPH)

def register_key_provider(
    name: str,
    fn: Callable[[Any, Any], Hashable],
    precapture_lengths: Callable[[int], list[list[int]]] | None = None,
) -> None:

    _KEY_PROVIDERS.append((name, fn))
    if precapture_lengths is not None:
        _PRECAPTURE_LENGTHS.append(precapture_lengths)

def record_forward_fn(manager: Any, desc: Any, forward_fn: Callable[[CUDAGraphMode], Any]) -> None:

    fns = manager.__dict__.setdefault("_q36_forward_fns", {})
    fns[desc] = forward_fn

def early_copy(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> bool:

    ws = _ACTIVE
    if ws is None or not ws.capturing or ws._early_stream is None or not ws._early_open:
        return False
    from vllm.q36.decode_step.copy import copy_words

    with torch.cuda.stream(ws._early_stream):
        copy_words(pairs)
    ev = torch.cuda.Event()
    ev.record(ws._early_stream)
    torch.cuda.current_stream().wait_event(ev)
    ws._early_events.append(ev)
    return True

def early_branch(fn: Callable[[], Any]) -> torch.cuda.Event | None:

    ws = _ACTIVE
    if ws is None or not ws.capturing or ws._early_stream is None or not ws._early_open:
        return None
    with torch.cuda.stream(ws._early_stream):
        fn()
    ev = torch.cuda.Event()
    ev.record(ws._early_stream)
    ws._early_events.append(ev)
    return ev

class _OutputTap:

    def __init__(self) -> None:
        self.value: torch.Tensor | None = None

    def __setitem__(self, key: Any, value: torch.Tensor) -> None:
        if not (isinstance(key, slice) and key.start is None and key.step is None and key.stop == value.shape[0]):
            raise RuntimeError(f"q36 whole-step direct logits: unexpected store {key!r}")
        self.value = value

    def __getitem__(self, key: Any) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("q36 whole-step direct logits: the target forward stored no output")
        return self.value[key]

def inline(manager: Any, desc: Any) -> bool:

    ws = _ACTIVE
    if ws is None or not ws.capturing:
        return False
    fn = manager.__dict__.get("_q36_forward_fns", {}).get(desc)
    if fn is None:
        raise RuntimeError(f"q36 whole-step: no recorded forward function for {desc}")
    ws.inline_calls[id(manager)] += 1
    fn(CUDAGraphMode.FULL)
    return True

@dataclass(frozen=True, slots=True)
class SamplingKey:

    needs_processing: bool
    may_mask: bool
    temperature: bool
    min_p: bool
    top_k: bool
    top_p: bool
    any_greedy: bool
    any_seed: bool
    penalties: bool

@dataclass(frozen=True, slots=True)
class StepKey:
    num_reqs: int
    desc: Any
    num_spec: int
    parity: int
    sampling: SamplingKey
    logprobs: tuple[int, int] | None
    extra: tuple = ()

    def label(self) -> str:
        s = self.sampling
        cls = "greedy" if s.any_greedy and not s.top_k else ("pen" if s.penalties else "") + (
            "topk" if s.top_k else "") + ("topp" if s.top_p else "") + ("seed" if s.any_seed else "")
        return f"whole-step n={self.num_reqs} k={self.num_spec} par={self.parity} {cls or 'plain'}"

    def unparitied(self) -> StepKey:
        return StepKey(self.num_reqs, self.desc, self.num_spec, 0, self.sampling, self.logprobs, self.extra)

@dataclass
class Entry:
    key: StepKey
    graph: torch.cuda.CUDAGraph
    input_batch: Any
    async_output: Any
    event: torch.cuda.Event
    num_spec: int
    precaptured: bool

    uva: list = field(default_factory=list)
    replays: int = 0
    capture_s: float = 0.0

@dataclass
class Pending:
    mode: str
    key: StepKey
    entry: Entry | None
    input_batch: Any
    batch_desc: Any
    attn_metadata: Any
    slot_mappings_by_layer: Any
    dp_sync_state: Any
    finished_req_ids: set[str]
    cudagraph_stats: Any
    ec_connector_output: Any
    num_spec: int

_COPY_FIELDS = ("idx_mapping", "expanded_idx_mapping")
_CONST_FIELDS = ("cu_num_logits", "logits_indices", "expanded_local_pos")

class _UvaTracker:

    def __init__(self, runner: Any):
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self.tensors: list[Any] = []
        seen: set[int] = set()

        def walk(obj: Any, depth: int) -> None:
            if obj is None or id(obj) in seen or depth > 3:
                return
            seen.add(id(obj))
            if isinstance(obj, UvaBackedTensor):
                self.tensors.append(obj)
                return
            if isinstance(obj, (list, tuple)):
                for o in obj:
                    walk(o, depth + 1)
                return
            if isinstance(obj, (torch.Tensor, np.ndarray, str, int, float, bool, dict)) or not hasattr(
                obj, "__dict__"
            ):
                return
            for v in vars(obj).values():
                walk(v, depth + 1)

        for root in (runner.sampler, runner.req_states, runner.block_tables, runner.speculator, runner.model_state,
                     runner.rejection_sampler):
            walk(root, 0)

    def snapshot(self) -> list:
        out = []
        for t in self.tensors:
            ptr = t.gpu.data_ptr()
            buf = next((b for b in t.pool._uva_bufs if hasattr(b, "np") and b.uva().data_ptr() == ptr), None)
            if buf is not None:
                out.append([t, buf, t.gpu])
        return out

    @staticmethod
    def sync(entries: list) -> int:
        n = 0
        for item in entries:
            t, buf, last = item
            g = t.gpu
            if g is last:
                continue
            if g.data_ptr() != buf.uva().data_ptr():
                m = t.np.shape[0]
                buf.np[:m] = t.np
                n += 1
            item[2] = g
        return n

class WholeStepGraphs:

    def __init__(self, runner: Any):
        global _ACTIVE
        self.runner = runner
        self.entries: dict[StepKey, Entry] = {}
        self.pending: Pending | None = None
        self.parity = 0
        self.last_replayed_entry: Entry | None = None
        self.last_replayed_idx_np: Any = None
        self.capturing = False
        self.precapturing = False
        self.lazy_capture = not bool(GRAPH_NO_LAZY_CAPTURE)
        self.max_graphs = int(GRAPH_MAX_GRAPHS.get()) or 1024
        self.single_step = bool(GRAPH_SINGLE_STEP)
        self.verify = bool(GRAPH_VERIFY)
        self.seen: set[StepKey] = set()
        self.blacklist: set[StepKey] = set()
        self.inline_calls: Counter = Counter()
        self.counts: Counter = Counter()
        self.fallbacks: Counter = Counter()
        self.capture_time_s = 0.0
        self.precapture_time_s = 0.0
        self._stats_logged_at = time.monotonic()
        self._extra_fields_logged: set[str] = set()
        self._uva: _UvaTracker | None = None
        self.r5_last: Any = None
        self.r5_check: Any = None

        self.runtime_enabled = True

        max_b = int(GRAPH_PRECAPTURE_MAX_B.get()) or 32
        eq = int(GRAPH_PRECAPTURE_EQUAL_MAX_B.get()) or 256
        self.max_capture_reqs = min(runner.max_num_reqs, max(max_b, runner.max_num_reqs if eq < 0 else eq))

        self.timing = bool(GRAPH_TIMING)
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._timed_ms: list[float] = []
        self._period_ms: list[float] = []

        from vllm.q36.flags_decode_step import GRAPH_EARLY_COPIES

        self._early_stream = torch.cuda.Stream() if GRAPH_EARLY_COPIES else None
        self._early_fork = torch.cuda.Event() if GRAPH_EARLY_COPIES else None
        self._early_open = False
        self._early_events: list[torch.cuda.Event] = []

        from vllm.q36 import flags_w3_verify_tail as _vt

        self._vt_direct = _vt.on("direct")
        self._vt_pre = _vt.on("pre")
        self.direct_logits = False
        _ACTIVE = self

    def _ineligible(self, input_batch: Any, batch_desc: Any, dp_sync_state: Any, scheduler_output: Any) -> str | None:
        r = self.runner
        spec = r.speculator
        sampler = r.sampler
        if sampler is None or r.rejection_sampler is None:
            return "no sampler / rejection sampler"
        if spec is None:
            return "no speculator"
        if input_batch.has_prefill or not input_batch.decode_graph_eligible:
            return "prefill rows (mixed step)"
        k = scheduler_output.num_spec_tokens_to_schedule
        if scheduler_output.skip_drafts or k < 1:
            return "no drafts this step"
        n = input_batch.num_reqs
        if input_batch.num_tokens != n * (k + 1) or input_batch.num_draft_tokens != n * k:
            return "verify widths not uniform"
        if batch_desc.cg_mode != CUDAGraphMode.FULL:
            return "target step has no FULL graph"
        if batch_desc.num_ubatches != 1:
            return "microbatching"
        if input_batch.has_structured_output_reqs:
            return "structured output"
        if dp_sync_state is not None or r.dp_size > 1:
            return "data parallel"
        if r.use_pp or r.pcp_manager is not None or r.dcp_size > 1:
            return "pipeline / context parallel"
        if r.lora_config is not None:
            return "LoRA"
        if r.uses_inputs_embeds or r.encoder_cache is not None:
            return "multimodal / input embeddings"
        if r.use_aux_hidden_state_outputs or r.aux_output_connector is not None:
            return "auxiliary outputs"
        if r.adaptive_verification is not None:
            return "adaptive verification"
        if r.fast_prefill is not None or r.masked_token_ids is not None:
            return "fast prefill / masked tokens"
        if r.batch_sharder is not None:
            return "batch-sharded sampling"
        if sampler.return_sampling_mask or sampler.trace_replay_state is not None:
            return "sampling mask / trace replay"
        if type(sampler).__name__ != "Sampler" or getattr(r.rejection_sampler, "watermark_key", None) is not None:
            return "watermarking / custom sampler"
        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

        if r.kv_connector is not NO_OP_KV_CONNECTOR and not self._connector_ok():
            return "KV connector"
        if r.parallel_config.enable_eplb:
            return "EPLB"
        if not getattr(spec, "supports_decode_metadata_update", False) and k > 1:
            return "draft decode metadata not updated in place"
        if not getattr(spec, "can_reuse_target_attn_metadata", False):
            return "draft prefill rebuilds attention metadata"
        idx = input_batch.idx_mapping_np
        plw = r.prompt_logprobs_worker
        if plw is None or plw.uses_prompt_logprobs[idx].any() or getattr(plw, "token_id_scores", None):
            return "prompt logprobs"
        for proc in sampler.logits_processors:
            name = type(proc).__name__
            if name == "PenaltiesState":
                continue
            if name == "LogitBiasState":
                if proc.use_logit_bias[idx].any():
                    return "logit bias"
            elif name == "BadWordsState":
                if proc.num_bad_words.np[idx].max(initial=0) != 0:
                    return "bad words"
            else:
                return f"logits processor {name}"
        tb = sampler.thinking_budget_state
        if getattr(tb, "enabled", False) and tb.use_thinking_budget[idx].any():
            return "thinking budget"
        return None

    def _connector_ok(self) -> bool:

        ok = getattr(self, "_connector_ok_cached", None)
        if ok is None:
            from vllm.q36.kv_capacity.host_tier import whole_step_connector_ok

            ok = self._connector_ok_cached = whole_step_connector_ok(self.runner.kv_connector)
            if ok and EARLY_RESULT:
                early_result_stock_steps(self.runner.kv_connector)
        return ok

    def _sampling_key(self, input_batch: Any) -> SamplingKey:
        sampler = self.runner.sampler
        st = sampler.sampling_states
        idx = input_batch.idx_mapping_np
        temp = st.temperature.np[idx]
        return SamplingKey(
            needs_processing=bool(sampler.needs_logits_processing[idx].any()),
            may_mask=bool(sampler.may_mask_logits[idx].any()),
            temperature=bool(((temp != 0.0) & (temp != 1.0)).any()),
            min_p=bool((st.min_p.np[idx] != 0.0).any()),
            top_k=bool((st.top_k.np[idx] != st.vocab_size).any()),
            top_p=bool((st.top_p.np[idx] != 1.0).any()),
            any_greedy=bool(st.any_greedy(idx)),
            any_seed=bool(st.any_explicit_seed(idx)),
            penalties=bool(sampler.penalties_state.use_penalty[idx].any()),
        )

    def _fallback(self, reason: str) -> None:
        self.fallbacks[reason] += 1
        if self.verify or self.fallbacks[reason] == 1:
            logger.info("q36 whole-step graph: stock step (%s)", reason)

    def select(
        self,
        input_batch: Any,
        batch_desc: Any,
        attn_metadata: Any,
        slot_mappings_by_layer: Any,
        dp_sync_state: Any,
        scheduler_output: Any,
        cudagraph_stats: Any,
        ec_connector_output: Any,
    ) -> bool:

        if self.capturing:
            return False
        self.counts["selections"] += 1
        if not self.runtime_enabled:
            self._fallback("disabled at runtime")
            return False
        reason = self._ineligible(input_batch, batch_desc, dp_sync_state, scheduler_output)
        if reason is not None:
            self._fallback(reason)
            return False
        k = scheduler_output.num_spec_tokens_to_schedule
        sampler = self.runner.sampler
        extra = tuple((name, fn(input_batch, attn_metadata)) for name, fn in _KEY_PROVIDERS)
        key = StepKey(
            num_reqs=input_batch.num_reqs,
            desc=batch_desc,
            num_spec=k,
            parity=self.parity,
            sampling=self._sampling_key(input_batch),
            logprobs=sampler.get_logprobs_dims(input_batch.idx_mapping_np),
            extra=extra,
        )
        entry = self.entries.get(key)
        if entry is None:
            base = key.unparitied()
            if base in self.blacklist:
                self._fallback("key failed to capture")
                return False
            if not (self.precapturing or self.lazy_capture):
                self._fallback("no pre-captured graph (VLLM_Q36_GRAPH_NO_LAZY_CAPTURE)")
                return False
            if key.num_reqs > self.max_capture_reqs:
                self._fallback("more requests than the largest graph size")
                return False
            if base not in self.seen:

                self.seen.add(base)
                self._fallback("first sight of a key (stock step warms it)")
                return False
            if len(self.entries) >= self.max_graphs:
                self._fallback("graph limit reached")
                return False
            mode = "capture"
        else:
            mode = "replay"
        self.pending = Pending(
            mode=mode,
            key=key,
            entry=entry,
            input_batch=input_batch,
            batch_desc=batch_desc,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            dp_sync_state=dp_sync_state,
            finished_req_ids=scheduler_output.finished_req_ids,
            cudagraph_stats=cudagraph_stats,
            ec_connector_output=ec_connector_output,
            num_spec=k,
        )

        self.runner.kv_connector.pre_forward(scheduler_output, input_batch, attn_metadata=attn_metadata)
        if _R5_GRAPH_PREP:
            from vllm.q36.host_runtime.graph_prep import Last

            self.r5_last = Last(self.counts["selections"], key, input_batch, attn_metadata, slot_mappings_by_layer)
        return True

    def run_pending(self, grammar_output: Any) -> Any:
        p = self.pending
        assert p is not None
        self.pending = None
        assert grammar_output is None, "structured output steps are not whole-step eligible"

        _sd = _step_diff.get(self) if _R5_STEP_DIFF else None
        if p.mode == "capture":
            if _sd is not None:
                _sd.invalidate()
            entry = self._capture(p)
            if entry is None:

                return self._run_stock(p)
        else:
            entry = p.entry
            assert entry is not None
            self._refresh_inputs(entry, p.input_batch)
            if _sd is not None:
                chk = getattr(self, "r5_check", None)
                self.r5_check = None
                if chk is not None and chk[0] is not entry:
                    _sd._write({"event": "check_key_mismatch", "key": entry.key.label(), "want": chk[0].key.label()})
                _sd.before_replay(p.input_batch.idx_mapping_np, p.input_batch.num_reqs, entry.key.label(),
                                  check=chk[1] if chk is not None and chk[0] is entry else None)
        if self.timing and not self.precapturing:
            ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[0].record()
            entry.graph.replay()
            ev[1].record()
            self._events.append(ev)
            if len(self._events) >= 256:
                self._resolve_timing()
        else:
            entry.graph.replay()
        self.last_replayed_entry = entry
        self.last_replayed_idx_np = p.input_batch.idx_mapping_np
        if _sd is not None and not self.precapturing:
            _sd.after_replay(p.input_batch.idx_mapping_np)
        self.runner.kv_connector.finish_forward()
        if self.single_step:
            torch.cuda.synchronize()
        entry.replays += 1
        self.counts["replays"] += 1
        if not self.precapturing:
            self.counts["serving_replays"] += 1
        self.parity ^= 1
        out = self._make_output(entry, p)
        self._maybe_log_stats()
        return out

    def _run_stock(self, p: Pending) -> Any:

        from vllm.v1.worker.gpu.model_runner import ExecuteModelState

        r = self.runner
        hidden = r.cudagraph_manager.run_fullgraph(p.batch_desc)
        r.kv_connector.finish_forward()
        r.execute_model_state = ExecuteModelState(
            input_batch=p.input_batch,
            attn_metadata=p.attn_metadata,
            slot_mappings_by_layer=p.slot_mappings_by_layer,
            hidden_states=hidden,
            aux_hidden_states=None,
            dp_sync_state=p.dp_sync_state,
            finished_req_ids=p.finished_req_ids,
            ec_connector_output=p.ec_connector_output,
            cudagraph_stats=p.cudagraph_stats,
            num_spec_tokens_to_schedule=p.num_spec,
        )
        return r.sample_tokens(None)

    def _capture(self, p: Pending) -> Entry | None:
        from vllm.compilation.cudagraph_pool import capture_pool
        from vllm.model_executor.offloader.base import get_offloader
        from vllm.q36.launch_graph import audit
        from vllm.v1.worker.gpu.model_runner import ExecuteModelState

        r = self.runner
        t0 = time.perf_counter()
        manager = r.cudagraph_manager
        spec = r.speculator
        if self._uva is None:
            self._uva = _UvaTracker(r)
        uva = self._uva.snapshot()

        ib = p.input_batch
        for name in _COPY_FIELDS + _CONST_FIELDS:
            t = getattr(ib, name, None)
            if isinstance(t, torch.Tensor):
                setattr(ib, name, t.clone())
        if self.verify:
            torch.cuda.synchronize()
            mem0 = (torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved(), torch.cuda.memory_allocated())

        self.direct_logits = self._vt_direct and self._logits_are_tokens(ib)
        if self._vt_pre:
            from vllm.q36 import verify_tail

            verify_tail.prepare(r)
        get_offloader().sync_prev_onload()
        graph = torch.cuda.CUDAGraph()
        event = torch.cuda.Event(blocking=True, external=True)
        copy_stream = r.output_copy_stream
        saved_main = r.__dict__.get("main_stream")
        self.inline_calls.clear()
        self.capturing = True
        result = None
        err: BaseException | None = None

        conn_was_disabled = getattr(r.kv_connector, "_disabled", None)
        if conn_was_disabled is not None:
            r.kv_connector.set_disabled(True)
        try:
            with (
                audit.graph_label(p.key.label()),
                capture_pool(manager.pool, r.vllm_config) as pool,
                torch.cuda.graph(graph, pool, capture_error_mode="thread_local"),
            ):
                capture_stream = torch.cuda.current_stream()

                r.__dict__["main_stream"] = capture_stream
                if self._early_stream is not None:

                    self._early_fork.record(capture_stream)
                    self._early_stream.wait_event(self._early_fork)
                    self._early_open = True
                    self._early_events.clear()
                try:
                    if self.direct_logits:
                        hidden = self._target_forward_direct(manager, p.batch_desc)
                    else:
                        hidden = manager.run_fullgraph(p.batch_desc)
                    r.execute_model_state = ExecuteModelState(
                        input_batch=p.input_batch,
                        attn_metadata=p.attn_metadata,
                        slot_mappings_by_layer=p.slot_mappings_by_layer,
                        hidden_states=hidden,
                        aux_hidden_states=None,
                        dp_sync_state=None,
                        finished_req_ids=set(),
                        ec_connector_output=None,
                        cudagraph_stats=None,
                        num_spec_tokens_to_schedule=p.num_spec,
                    )
                    result = r.sample_tokens(None)

                    event.record(copy_stream)
                    capture_stream.wait_stream(copy_stream)
                    get_offloader().join_after_forward()
                    if self._early_open:

                        capture_stream.wait_stream(self._early_stream)
                finally:
                    self._early_open = False
                    if saved_main is not None:
                        r.__dict__["main_stream"] = saved_main
                    else:
                        r.__dict__.pop("main_stream", None)
        except BaseException as e:  # noqa: BLE001 - a failed capture falls back to stock
            err = e
        finally:
            self.capturing = False
            self.direct_logits = False
            if self._vt_pre:
                from vllm.q36 import verify_tail

                verify_tail.end_step()
            if conn_was_disabled is not None:
                r.kv_connector.set_disabled(conn_was_disabled)
        base = p.key.unparitied()
        if err is not None:
            self.blacklist.add(base)
            logger.warning("q36 whole-step capture of %s failed, key runs stock: %r", p.key.label(), err)
            torch.cuda.synchronize()
            return None

        expect = {id(manager): 1}
        if spec is not None:
            pm = getattr(spec, "prefill_cudagraph_manager", None)
            dm = getattr(spec, "decode_cudagraph_manager", None)
            if pm is not None:
                expect[id(pm)] = 1
            if dm is not None and p.num_spec > 1:
                expect[id(dm)] = 1
        got = {m: self.inline_calls.get(m, 0) for m in expect}
        if got != expect or sum(self.inline_calls.values()) != sum(expect.values()):
            self.blacklist.add(base)
            logger.warning(
                "q36 whole-step capture of %s inlined %s FULL graphs (want %s); key runs stock",
                p.key.label(), dict(self.inline_calls), expect,
            )
            return None
        if self.verify:
            self._check_consts(p.input_batch)
            torch.cuda.synchronize()
            free1, res1, al1 = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
            logger.info(
                "q36 whole-step capture memory %s: device %.1f MiB (torch reserved %+.1f MiB, allocated %+.1f MiB)",
                p.key.label(), (mem0[0] - free1) / 2**20, (res1 - mem0[1]) / 2**20, (al1 - mem0[2]) / 2**20,
            )
        entry = Entry(
            key=p.key,
            graph=graph,
            input_batch=p.input_batch,
            async_output=result,
            event=event,
            num_spec=p.num_spec,
            precaptured=self.precapturing,
            uva=uva,
            capture_s=time.perf_counter() - t0,
        )
        self.entries[p.key] = entry
        self.capture_time_s += entry.capture_s
        self.counts["precaptures" if self.precapturing else "lazy_captures"] += 1
        if not self.precapturing:
            logger.info("q36 whole-step graph captured in serving: %s (%.1f ms)", p.key.label(), 1e3 * entry.capture_s)
        return entry

    @staticmethod
    def _logits_are_tokens(ib: Any) -> bool:

        li = getattr(ib, "logits_indices", None)
        if not isinstance(li, torch.Tensor) or li.dim() != 1 or li.shape[0] != ib.num_tokens or li.shape[0] == 0:
            return False
        return bool(torch.equal(li, torch.arange(li.shape[0], device=li.device, dtype=li.dtype)))

    @staticmethod
    def _target_forward_direct(manager: Any, desc: Any) -> Any:

        real = manager.hidden_states
        if real is None or getattr(manager, "use_aux_hidden_state_outputs", False):
            return manager.run_fullgraph(desc)
        tap = _OutputTap()
        manager.hidden_states = tap
        try:
            out = manager.run_fullgraph(desc)
        finally:
            manager.hidden_states = real
        if tap.value is None:
            raise RuntimeError("q36 whole-step direct logits: the target forward stored no output")
        return out

    def _check_consts(self, ib: Any) -> None:
        n = ib.num_reqs
        q = ib.num_tokens // n
        dev = ib.idx_mapping.device
        want = {
            "cu_num_logits": torch.arange(n + 1, device=dev, dtype=ib.cu_num_logits.dtype) * q,
            "logits_indices": torch.arange(n * q, device=dev, dtype=ib.logits_indices.dtype),
            "expanded_local_pos": torch.arange(q, device=dev, dtype=ib.expanded_local_pos.dtype).repeat(n),
        }
        for name, w in want.items():
            t = getattr(ib, name)
            if t.shape != w.shape or not torch.equal(t, w):
                raise RuntimeError(f"q36 whole-step: {name} is not the uniform-decode constant: {t} vs {w}")

    def _refresh_inputs(self, entry: Entry, live: Any) -> None:
        if _UvaTracker.sync(entry.uva):
            self.counts["uva_syncs"] += 1
        cap = entry.input_batch
        for name in _COPY_FIELDS:
            src, dst = getattr(live, name), getattr(cap, name)
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src, non_blocking=True)
        if self.verify:
            self._check_consts(live)
            for name in _CONST_FIELDS:
                if not torch.equal(getattr(live, name), getattr(cap, name)):
                    raise RuntimeError(f"q36 whole-step: {name} differs from the captured constant")

            for name in type(live).__slots__:
                a, b = getattr(live, name), getattr(cap, name)
                if (
                    isinstance(a, torch.Tensor)
                    and a.is_cuda
                    and name not in _COPY_FIELDS + _CONST_FIELDS
                    and a.data_ptr() != b.data_ptr()
                    and name not in self._extra_fields_logged
                ):
                    self._extra_fields_logged.add(name)
                    logger.warning("q36 whole-step: InputBatch.%s is not a persistent buffer", name)
        self.runner.speculator.draft_max_seq_len = min(
            int(live.seq_lens_cpu_upper_bound[: live.num_reqs].max()) + entry.num_spec,
            self.runner.speculator.max_model_len,
        )

    def _make_output(self, entry: Entry, p: Pending) -> Any:

        from vllm.v1.outputs import ModelRunnerOutput

        r = self.runner
        ib = p.input_batch
        mro = ModelRunnerOutput(
            req_ids=ib.req_ids,
            sampled_token_ids=None,  # type: ignore[arg-type]
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
            cudagraph_stats=p.cudagraph_stats,
        )
        out = copy.copy(entry.async_output)
        out.model_runner_output = mro
        out.copy_event = entry.event
        out.prompt_logprobs_dict = {}
        out.prompt_token_id_logprobs_dict = {}

        out.take_kv_transfer_results = r.kv_connector.transfer_results_taker()
        mro.kv_connector_output = r.kv_connector.post_forward(p.finished_req_ids, defer_finalize=True)
        r.kv_connector.finalize_step()
        mro.ec_connector_output = p.ec_connector_output

        r.draft_tokens_handler.set_draft_tokens(ib, _width_view(p.num_spec))
        return out

    def _resolve_timing(self) -> None:
        if not self._events:
            return
        self._events[-1][1].synchronize()
        prev = None
        for a, b in self._events:
            self._timed_ms.append(a.elapsed_time(b))
            if prev is not None:
                self._period_ms.append(prev.elapsed_time(a))
            prev = a
        self._events.clear()

    def timing_stats(self) -> dict[str, Any]:
        self._resolve_timing()
        if not self._timed_ms:
            return {}
        t = np.array(self._timed_ms)

        per = np.array([p for p in self._period_ms if p < 3 * float(np.median(t))]) if self._period_ms else t
        return {
            "replays_timed": int(t.size),
            "replay_gpu_ms_mean": round(float(t.mean()), 4),
            "step_period_ms_mean": round(float(per.mean()), 4) if per.size else None,
            "outside_graph_ms_mean": round(float(per.mean() - t.mean()), 4) if per.size else None,
        }

    def stats(self) -> dict[str, Any]:
        sel = self.counts["selections"]
        return {
            "graphs": len(self.entries),
            "precaptured": sum(e.precaptured for e in self.entries.values()),
            "selections": sel,
            "replays": self.counts["replays"],
            "serving_replays": self.counts["serving_replays"],
            "lazy_captures": self.counts["lazy_captures"],
            "uva_syncs": self.counts["uva_syncs"],
            "stock_steps": sum(self.fallbacks.values()),
            "fallbacks": dict(self.fallbacks),
            "capture_s": round(self.capture_time_s, 2),
            "precapture_s": round(self.precapture_time_s, 2),
            **({"timing": self.timing_stats()} if self.timing else {}),
        }

    def _maybe_log_stats(self) -> None:
        if self.precapturing:
            return
        now = time.monotonic()
        if now - self._stats_logged_at >= STATS_LOG_INTERVAL_S:
            self._stats_logged_at = now
            logger.info("q36 whole-step stats: %s", self.stats())

    def precapture(self) -> None:

        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

        if EARLY_RESULT and self.runner.kv_connector is not NO_OP_KV_CONNECTOR:
            self._connector_ok()
        raw = str(GRAPH_PRECAPTURE.get()).strip().lower() or "serving,greedy"
        if raw in ("none", "0", "off"):
            return
        classes = []
        for c in raw.split(","):
            c = c.strip()
            if c == "all":
                classes += ["serving", "greedy", "filtered", "min-p"]
            elif c:
                classes.append(c)
        classes = list(dict.fromkeys(classes))
        r = self.runner
        top = min(self.max_capture_reqs, self.max_graphs // (2 * max(len(classes), 1)))
        if r.speculator is None or top < 1:
            return
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free0, reserved0 = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()
        before = len(self.entries)
        self.precapturing = True
        try:
            for cls in classes:
                _precapture_class(self, _sampling_params(cls), top)
        finally:
            self.precapturing = False
            torch.cuda.synchronize()
        n = len(self.entries) - before
        self.precapture_time_s = time.perf_counter() - t0
        torch.cuda.empty_cache()
        used = free0 - torch.cuda.mem_get_info()[0]
        pool = torch.cuda.memory_reserved() - reserved0
        logger.info(
            "q36 whole-step pre-capture: %d graphs (request counts 1..%d, classes %s, both parities) in %.1f s; "
            "torch reserved (graph pool) %+.0f MiB; device memory %.0f MiB, which includes the KV / state blocks the "
            "synthetic requests committed (graph exec memory is ~7 MiB per graph); stock fallbacks during "
            "pre-capture: %s",
            n, top, ",".join(classes), self.precapture_time_s, pool / 2**20, used / 2**20, dict(self.fallbacks),
        )
        self.fallbacks.clear()

def early_result_stock_steps(kv_connector: Any) -> bool:

    inner = getattr(kv_connector, "kv_connector", None)
    start = getattr(kv_connector, "_start_load_kv", None)
    if not getattr(kv_connector, "requires_step_completion", False):
        return False
    if inner is None or getattr(inner, "requires_kv_delivery", True) or not getattr(start, "_q36_ordered", False):
        logger.info("q36 early result: KV connector %s keeps its step-completion wait", type(inner).__name__)
        return False
    kv_connector.requires_step_completion = False
    kv_connector._q36_early_cleared = True
    logger.info("q36 early result: stock steps report tokens at the verify sampler's D2H (host-tier loads ordered "
                "after the compute stream; %s step-completion wait cleared)", type(inner).__name__)
    return True

def _width_view(k: int) -> torch.Tensor:
    return _WIDTHS.setdefault(k, torch.empty((0, k), dtype=torch.int64))

_WIDTHS: dict[int, torch.Tensor] = {}

def _sampling_params(cls: str):
    from vllm import SamplingParams

    if cls in ("serving", "sampled-with-penalty"):

        return SamplingParams(temperature=1.0, top_k=32, top_p=0.9, presence_penalty=1.0, max_tokens=8192)
    if cls == "greedy":
        return SamplingParams(temperature=0.0, max_tokens=8192)
    if cls == "filtered":
        return SamplingParams(temperature=1.0, top_k=50, top_p=0.9, max_tokens=8192)
    if cls == "min-p":
        return SamplingParams(temperature=0.8, min_p=0.1, top_k=40, top_p=0.95, max_tokens=8192)
    raise ValueError(f"VLLM_Q36_GRAPH_PRECAPTURE: unknown sampling class {cls!r}")

_PRECAPTURE_ROUND = 0

@torch.inference_mode()
def _precapture_class(ws: WholeStepGraphs, sampling_params: Any, top: int) -> None:

    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
    from vllm.v1.request import Request
    from vllm.v1.worker.gpu.warmup import _warmup_block_counter, _WarmupBlockIds

    r = ws.runner
    k = r.vllm_config.num_scheduled_spec_tokens
    q = r.decode_query_len
    prompt_len = q + 1
    prompt = [(i * 7919 + 11) % 50000 + 100 for i in range(prompt_len)]
    kv_groups = r.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(r)
    steps = 3
    worst = [block_count(prompt_len + steps * q, g) for g in kv_groups]
    if any(worst):
        fits = _WarmupBlockIds(r).num_reqs_fitting(worst)
        if fits < top:
            logger.warning("q36 whole-step pre-capture: KV blocks fit %d of %d synthetic requests", fits, top)
            top = max(1, fits)
        _WarmupBlockIds(r).ensure(top, worst)

    def run(so: SchedulerOutput) -> None:
        r.execute_model(so)
        r.sample_tokens(None)
        torch.cuda.synchronize()

    global _PRECAPTURE_ROUND
    _PRECAPTURE_ROUND += 1
    tag = _PRECAPTURE_ROUND
    r.kv_connector.set_disabled(True)
    live: list[str] = []
    try:

        for n in range(top, 0, -1):
            blocks = _WarmupBlockIds(r)
            ids = [f"_q36ws_{tag}_{n}_{i}_" for i in range(n)]
            held = [[block_count(prompt_len, g) for g in kv_groups] for _ in range(n)]
            computed = [prompt_len] * n
            so = SchedulerOutput.make_empty()
            so.num_spec_tokens_to_schedule = k
            so.scheduled_new_reqs = [
                NewRequestData.from_request(
                    Request(ids[i], prompt, sampling_params, None),
                    block_ids=blocks.alloc(held[i]),
                    prefill_token_ids=prompt,
                )
                for i in range(n)
            ]
            so.num_scheduled_tokens = {rid: prompt_len for rid in ids}
            so.total_num_scheduled_tokens = prompt_len * n
            live = ids
            run(so)
            for _ in range(steps):
                cached = CachedRequestData.make_empty()
                cached.req_ids = list(ids)
                cached.num_computed_tokens = list(computed)
                cached.num_output_tokens = [1] * n
                cached.new_block_ids = []
                for i in range(n):
                    deltas = [block_count(computed[i] + q, g) - h for g, h in zip(kv_groups, held[i])]
                    cached.new_block_ids.append(blocks.alloc(deltas) if any(deltas) else None)
                    held[i] = [h + d for h, d in zip(held[i], deltas)]
                so = SchedulerOutput.make_empty()
                so.num_spec_tokens_to_schedule = k
                so.scheduled_cached_reqs = cached
                so.num_scheduled_tokens = {rid: q for rid in ids}
                so.scheduled_spec_decode_tokens = {rid: [0] * k for rid in ids}
                so.total_num_scheduled_tokens = q * n
                run(so)
                computed = [c + q for c in computed]
            done = SchedulerOutput.make_empty()
            done.finished_req_ids = set(ids)
            r.execute_model(done)
            live = []
    finally:
        if live:
            done = SchedulerOutput.make_empty()
            done.finished_req_ids = set(live)
            r.execute_model(done)
        if r.speculator is not None:
            r.speculator.reset_state()
        r.kv_connector.set_disabled(False)
        if getattr(r, "kv_block_zeroer", None) is not None:
            r.kv_block_zeroer.zero_block_ids([0])
        torch.cuda.synchronize()
        kv = getattr(r, "extensible_kv_cache", None)
        if kv is not None:

            kv.commit(kv.min_committed_blocks, shrink=True)
            r.block_tables.clear_input_block_tables()

def stats_line() -> str:
    ws = _ACTIVE
    return "" if ws is None else str(ws.stats())

def is_capturing() -> bool:

    ws = _ACTIVE
    return bool(ws is not None and ws.capturing)
