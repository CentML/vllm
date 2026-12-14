# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36.host_runtime import ensure_ops

logger = init_logger(__name__)

def static_ok(runner: Any) -> bool:

    from vllm.q36.host_runtime.decode_prep import FusedDecodePrep

    return (
        getattr(runner, "q36_ws", None) is not None
        and runner.parallel_config.tensor_parallel_size == 1
        and FusedDecodePrep.static_ok(runner)
    )

class Last:

    __slots__ = ("sel", "key", "input_batch", "attn_metadata", "slot_mappings_by_layer", "entry_of")

    def __init__(self, sel: int, key: Any, input_batch: Any, attn_metadata: Any, slot_mappings_by_layer: Any):
        self.sel = sel
        self.key = key
        self.input_batch = input_batch
        self.attn_metadata = attn_metadata
        self.slot_mappings_by_layer = slot_mappings_by_layer

class GraphPrep:
    def __init__(self, runner: Any) -> None:
        ensure_ops()
        self.runner = runner
        self.ws = runner.q36_ws
        self.steps = 0
        self.declines: Counter = Counter()
        self._logged = 0
        ms = runner.model_state
        self.ms = ms
        bt = runner.block_tables
        self.block_sizes = [int(x) for x in bt.block_sizes_tensor.cpu().tolist()]
        ctx = getattr(ms, "_mamba_ctx", None)
        self.mamba_bs = int(ctx.block_size) if ctx is not None else 0
        self.max_bs = max(self.block_sizes + ([self.mamba_bs] if self.mamba_bs else []))
        from vllm.q36.flags_r5_steady import GRAPH_PREP_CHECK, STEP_DIFF

        self.check = bool(GRAPH_PREP_CHECK) and bool(STEP_DIFF.get())
        logger.info("q36 r5 graph prep on (block sizes %s, mamba block %d%s)", self.block_sizes, self.mamba_bs,
                    ", CHECK mode: stock prep runs, the kernel is compared" if self.check else "")

        from vllm.q36.flags_r6t_fv2 import GRAPH_PREP_V2

        self.v2: V2Static | None = None
        self.v2_steps = 0
        self._why = ""
        if GRAPH_PREP_V2:
            why = V2Static.unsupported(runner)
            if why is None:
                self.v2 = V2Static(runner)
                logger.info("q36 r6t graph prep v2 on: %s", self.v2.describe())
            else:
                logger.warning("q36 r6t graph prep v2 requested but off: %s", why)

    def _decline(self, why: str) -> bool:
        self.declines[why] += 1
        self._why = why
        return False

    def _steady(self, runner: Any, so: Any, brs: Any, desc: Any) -> tuple[Any, Any] | None:
        from vllm.config import CUDAGraphMode

        ws = self.ws
        last: Last | None = getattr(ws, "r5_last", None)
        if last is None:
            return None
        if last.sel != ws.counts["selections"]:
            self._decline("not right after a whole-step selection")
            return None
        if desc.cg_mode != CUDAGraphMode.FULL or brs.has_prefill or desc.num_ubatches != 1:
            self._decline("not a FULL decode step")
            return None
        prev = last.input_batch
        if brs.req_ids != prev.req_ids or not np.array_equal(brs.idx_mapping_np, prev.idx_mapping_np):
            self._decline("batch changed")
            return None
        k = so.num_spec_tokens_to_schedule
        if k != last.key.num_spec or k < 1 or so.skip_drafts or desc != last.key.desc:
            self._decline("width / descriptor changed")
            return None
        q = runner.decode_query_len
        n = len(brs.req_ids)
        nst = brs.num_scheduled_tokens
        if n > 256:
            self._decline("more than 256 rows")
            return None
        if q != k + 1 or brs.num_tokens != n * q or not bool((nst == q).all()):
            return None
        nd = brs.num_draft_tokens_np
        if nd is None or not bool((nd == k).all()) or brs.max_seq_len_np is not None:
            return None
        if so.has_structured_output_requests or so.pending_structured_output_tokens:
            return None

        if so.new_block_ids_to_zero or so.kv_cache_block_copies:
            self._decline("block zero / copy")
            return None
        for nb in so.scheduled_cached_reqs.new_block_ids:
            if nb is not None and any(len(g) for g in nb):
                self._decline("new KV block")
                return None

        nc = runner.req_states.num_computed_tokens_np[brs.idx_mapping_np].astype(np.int64)
        lo = np.maximum(nc - 2, 0)
        hi = nc + q
        for bs in self.block_sizes + ([self.mamba_bs] if self.mamba_bs else []):
            if not np.array_equal(lo // bs, hi // bs):
                self._decline("near a block boundary")
                return None
        key = replace(
            last.key,
            parity=ws.parity,
            sampling=ws._sampling_key(prev),
            logprobs=runner.sampler.get_logprobs_dims(brs.idx_mapping_np),
        )
        entry = ws.entries.get(key)
        if entry is None:
            self._decline("no graph for the key")
            return None
        return last, entry

    def try_step(self, runner: Any, so: Any, brs: Any, desc: Any, cudagraph_stats: Any = None) -> bool:

        self._why = ""
        got = self._steady(runner, so, brs, desc)
        if got is None:
            if self.v2 is not None and self._why in _V2_FROM:
                self.declines[self._why] -= 1
                return self._try_v2(runner, so, brs, desc, cudagraph_stats)
            return False
        last, entry = got
        if self.check:

            args = self.launch_args(runner, len(brs.req_ids), brs.idx_mapping_np, entry)
            self.ws.r5_check = (entry, lambda: torch.ops.q36_ops.host_graph_prep(*args))
            self.steps += 1
            return False
        ib = self._input_batch(runner, so, brs, desc, entry)
        self._launch(runner, ib, entry)
        ws = self.ws
        if not ws.select(ib, desc, last.attn_metadata, last.slot_mappings_by_layer, None, so, cudagraph_stats, None):

            self._decline("select refused")
            return False
        if ws.pending is None or ws.pending.entry is not entry:
            raise RuntimeError("q36 r5 graph prep: select picked another graph than the steady key's")
        self.steps += 1
        self._log(ib.num_reqs)
        return True

    def _log(self, n: int) -> None:
        tot = self.steps + self.v2_steps
        if tot in (1, 1000) or tot % (1000 if self.v2 is not None else 20000) == 0:
            logger.info("q36 r5 graph prep: %d steady steps, %d v2 steps (B=%d); stock steps by reason %s",
                        self.steps, self.v2_steps, n, dict(self.declines))

    def _try_v2(self, runner: Any, so: Any, brs: Any, desc: Any, cudagraph_stats: Any) -> bool:

        from vllm.config import CUDAGraphMode
        from vllm.q36.launch_graph.whole_step import _KEY_PROVIDERS, StepKey

        ws = self.ws
        last: Last | None = getattr(ws, "r5_last", None)
        if last is None:
            return False
        if desc.cg_mode != CUDAGraphMode.FULL or brs.has_prefill or desc.num_ubatches != 1:
            return self._decline("v2: not a FULL decode step")
        k = so.num_spec_tokens_to_schedule
        q = runner.decode_query_len
        n = len(brs.req_ids)
        if k < 1 or so.skip_drafts or q != k + 1:
            return self._decline("v2: no drafts / width")
        if n > 256:
            return self._decline("more than 256 rows")
        nst = brs.num_scheduled_tokens
        if brs.num_tokens != n * q or not bool((nst == q).all()):
            return self._decline("v2: not uniform")
        nd = brs.num_draft_tokens_np
        if nd is None or not bool((nd == k).all()) or brs.max_seq_len_np is not None:
            return self._decline("v2: not uniform")
        if not brs.decode_graph_eligible:
            return self._decline("v2: not uniform")
        if so.has_structured_output_requests or so.pending_structured_output_tokens:
            return self._decline("v2: structured output")
        if so.new_block_ids_to_zero or so.kv_cache_block_copies:
            return self._decline("block zero / copy")
        for nb in so.scheduled_cached_reqs.new_block_ids:
            if nb is not None and any(len(g) for g in nb):
                return self._decline("new KV block")
        if so.scheduled_new_reqs:
            return self._decline("v2: new request rows")
        idx_np = brs.idx_mapping_np
        if idx_np is None or len(idx_np) != n or bool((idx_np < 0).any()):
            return self._decline("v2: idx")
        nc = runner.req_states.num_computed_tokens_np[idx_np].astype(np.int64)
        lo = np.maximum(nc - 2, 0)
        hi = nc + q
        for bs in self.block_sizes + ([self.mamba_bs] if self.mamba_bs else []):
            if not np.array_equal(lo // bs, hi // bs):
                return self._decline("near a block boundary")
        num_reqs_padded = desc.num_reqs or n
        if num_reqs_padded < n or num_reqs_padded > self.v2.max_rows:
            return self._decline("v2: padded rows")
        probe = _KeyProbe(idx_np, n)
        key = StepKey(
            num_reqs=n,
            desc=desc,
            num_spec=k,
            parity=ws.parity,
            sampling=ws._sampling_key(probe),
            logprobs=runner.sampler.get_logprobs_dims(idx_np),
            extra=tuple((name, fn(probe, None)) for name, fn in _KEY_PROVIDERS),
        )
        entry = ws.entries.get(key)
        if entry is None:
            return self._decline("v2: no graph for the key")
        ib = self._input_batch(runner, so, brs, desc, entry)
        why = ws._ineligible(ib, desc, None, so)
        if why is not None:
            return self._decline("v2: whole-step ineligible")
        bt = runner.block_tables
        num_bt_rows = max(num_reqs_padded, bt._num_dirty_rows)
        args = self.v2.args(runner, n, q, num_reqs_padded, num_bt_rows, ib.num_tokens_after_padding, idx_np, entry)
        if self.check:

            from vllm.q36.host_runtime import step_diff as _sd

            sd = _sd.get(ws)
            if sd is not None:
                sd.snapshot_pre(idx_np)
                ws.r5_check = (entry, lambda: torch.ops.q36_ops.host_graph_prep_v2(*args))
            self.v2_steps += 1
            return False
        torch.ops.q36_ops.host_graph_prep_v2(*args)
        bt._num_dirty_rows = n
        if not ws.select(ib, desc, last.attn_metadata, last.slot_mappings_by_layer, None, so, cudagraph_stats, None):

            return self._decline("select refused")
        if ws.pending is None or ws.pending.entry is not entry:
            raise RuntimeError("q36 r6t graph prep v2: select picked another graph than the step's key")
        self.v2_steps += 1
        self._log(n)
        return True

    def _input_batch(self, runner: Any, so: Any, brs: Any, desc: Any, entry: Any) -> Any:

        from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints
        from vllm.v1.worker.gpu.input_batch import InputBatch

        cap = entry.input_batch
        n = len(brs.req_ids)
        q = runner.decode_query_len
        nst = brs.num_scheduled_tokens
        ib_buf = runner.input_buffers
        rs = runner.req_states
        num_reqs_padded = desc.num_reqs or n
        num_tokens_padded = max(n * q, desc.num_tokens)
        cu_np = np.arange(0, (n + 1) * q, q, dtype=np.int32)
        qsl_np = np.full(num_reqs_padded + 1, n * q, dtype=np.int32)
        qsl_np[: n + 1] = cu_np
        num_computed_tokens_np = rs.num_computed_tokens_np[brs.idx_mapping_np]
        seq_ub = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(num_computed_tokens_np, nst, out=seq_ub[:n])
        return InputBatch(
            req_ids=brs.req_ids,
            num_reqs=n,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=cap.idx_mapping,
            idx_mapping_np=brs.idx_mapping_np,
            expanded_idx_mapping=cap.expanded_idx_mapping,
            expanded_local_pos=cap.expanded_local_pos,
            num_scheduled_tokens=nst,
            num_tokens=n * q,
            num_tokens_after_padding=num_tokens_padded,
            num_draft_tokens=n * (q - 1),
            num_draft_tokens_per_req=brs.num_draft_tokens_np,
            num_admitted_draft_tokens=None,
            query_start_loc=ib_buf.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=qsl_np,
            seq_lens=ib_buf.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_ub),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=brs.prefill_len_np,
            num_computed_prefill_tokens_np=brs.num_computed_prefill_tokens_np,
            is_prefilling_np=brs.is_prefilling_np,
            has_prefill=False,
            prefill_runs_as_decode_np=brs.prefill_runs_as_decode_np,
            decode_graph_eligible=brs.decode_graph_eligible,
            max_seq_len_np=None,
            input_ids=ib_buf.input_ids[:num_tokens_padded],
            positions=ib_buf.positions[:num_tokens_padded],
            is_padding=ib_buf.is_padding[:num_tokens_padded],
            logits_indices=cap.logits_indices,
            cu_num_logits=cap.cu_num_logits,
            cu_num_logits_np=cu_np,
            has_structured_output_reqs=so.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
            mamba_prefill_checkpoints=align_mamba_prefill_checkpoints(so.mamba_prefill_checkpoints, brs.req_ids),
        )

    def launch_args(self, runner: Any, n: int, idx_np: np.ndarray, entry: Any) -> tuple:
        cap = entry.input_batch
        return common_args(runner, n, idx_np) + (cap.idx_mapping, cap.expanded_idx_mapping)

    def _launch(self, runner: Any, ib: Any, entry: Any) -> None:
        torch.ops.q36_ops.host_graph_prep(*self.launch_args(runner, ib.num_reqs, ib.idx_mapping_np, entry))

_V2_FROM = frozenset({"not right after a whole-step selection", "batch changed", "width / descriptor changed"})

class _KeyProbe:

    __slots__ = ("idx_mapping_np", "num_reqs")

    def __init__(self, idx_np: np.ndarray, n: int):
        self.idx_mapping_np = idx_np
        self.num_reqs = n

class V2Static:

    @staticmethod
    def unsupported(runner: Any) -> str | None:
        ms = runner.model_state
        bt = runner.block_tables
        if not getattr(ms, "prefix_caching", False):
            return "mamba prefix caching off (the GDN builders gather their own state indices)"
        ctx = getattr(ms, "_mamba_ctx", None)
        if ctx is None or getattr(ctx, "aligned_state_indices", None) is None:
            return "no aligned mamba state indices"
        if ctx.aligned_state_indices.shape[2] != 1:
            return "more than one aligned state slot"
        if getattr(ctx, "replayssm", None) is not None or getattr(ms, "recoverssm", None) is not None:
            return "ReplaySSM / RecoverSSM state trackers"
        if getattr(ms, "_use_replayssm_trackers", False):
            return "ReplaySSM trackers"
        if getattr(ms, "num_speculative_tokens", 0) < 1:
            return "no speculative decoding"
        if getattr(ms, "_mamba_num_accepted_tokens_batch", None) is None:
            return "no accepted-count batch buffer"
        if bt.has_sliding_window_groups or bt.cp_size != 1:
            return "sliding window / CP block tables"
        try:
            ptrs = [int(x) for x in ctx.aligned_index_block_table_ptrs.cpu().tolist()]
            want = [int(bt.input_block_tables[g].data_ptr()) for g in ctx.mamba_group_ids]
            if [p & ((1 << 64) - 1) for p in ptrs] != want:
                return "aligned indices not read from the input block tables"
        except Exception as e:  # noqa: BLE001
            return f"aligned index tables: {e}"
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm.v1.worker.utils import groups_with_metadata_builders

        for groups in runner.attn_groups:
            for g in groups_with_metadata_builders(groups):
                b = g.get_metadata_builder(0)
                if isinstance(g.kv_cache_spec, MambaSpec):
                    if not isinstance(b, GDNAttentionMetadataBuilder):
                        return f"mamba builder {type(b).__name__}"
                    if not (b.use_spec_decode and b.use_full_cuda_graph and b.supports_update_block_table):
                        return "GDN builder without spec decode / FULL graph staging"
                    if b.vllm_config.cache_config.enable_prefix_caching is False:
                        return "GDN builder without prefix caching"
        return None

    def __init__(self, runner: Any) -> None:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm.v1.worker.utils import groups_with_metadata_builders

        ms = runner.model_state
        ctx = ms._mamba_ctx
        bt = runner.block_tables
        dev = runner.device
        max_reqs = runner.max_num_reqs
        max_tokens = runner.input_buffers.max_num_tokens
        self.scratch_i32 = torch.zeros(max_reqs + 1 + max_tokens, dtype=torch.int32, device=dev)
        self.scratch_i64 = torch.zeros(max_tokens, dtype=torch.int64, device=dev)
        self.aligned = ctx.aligned_state_indices
        self.mamba_groups = [int(g) for g in ctx.mamba_group_ids]
        self.mamba_bs = int(ctx.block_size)
        self.max_rows = int(self.aligned.shape[1])
        self.gdn_ssi: list[torch.Tensor] = []
        self.gdn_slots: list[torch.Tensor] = []
        self.gdn_rows: list[int] = []
        self.build_index = -1
        build = None
        seen: set[Any] = set()
        self.kbt: list[torch.Tensor] = []
        self.kbt_off: list[torch.Tensor] = []
        self.kbt_mul: list[int] = []
        self.kbt_group: list[int] = []
        self.kbt_cols: list[int] = []
        for gid, groups in enumerate(runner.attn_groups):
            for g in groups_with_metadata_builders(groups):
                b = g.get_metadata_builder(0)
                if isinstance(g.kv_cache_spec, MambaSpec):
                    assert isinstance(b, GDNAttentionMetadataBuilder)
                    key = (g.kv_cache_spec, type(b))
                    if key not in seen:
                        if build is not None:
                            raise RuntimeError("q36 r6t graph prep v2: more than one building GDN builder")
                        seen.add(key)
                        build = b
                        self.build_index = len(self.gdn_ssi)
                    self.gdn_ssi.append(b.spec_state_indices_tensor)
                    q36 = bool(getattr(b, "_q36", False))
                    self.gdn_slots.append(b.q36_slots if q36 else torch.empty(0, dtype=torch.int32, device=dev))
                    self.gdn_rows.append(self.mamba_groups.index(g.kv_cache_group_id))
                kbs = getattr(g, "kernel_block_size", None)
                if kbs is not None and getattr(g, "kernel_block_table", None) is not None:
                    bpk = g.kv_cache_spec.block_size // kbs
                    self.kbt.append(g.kernel_block_table[0])
                    self.kbt_off.append(g.kernel_block_offsets)
                    self.kbt_mul.append(int(getattr(g, "kernel_block_stride", 0) or bpk))
                    self.kbt_group.append(int(g.kv_cache_group_id))
                    self.kbt_cols.append(int(bt.input_block_tables[g.kv_cache_group_id].shape[1]))
        assert build is not None
        self.build = build
        self.masks = build.spec_sequence_masks
        self.tok_idx = build.spec_token_indx
        self.qsl = build.spec_query_start_loc
        self.rslots = build.q36_rslots if getattr(build, "_q36", False) else None
        self.dummy = int(getattr(build, "_q36_dummy_rslot", 0))

    def describe(self) -> str:
        return (f"mamba groups {self.mamba_groups} (block {self.mamba_bs}), {len(self.gdn_ssi)} GDN builders "
                f"(building #{self.build_index}), kernel block tables of groups {self.kbt_group} "
                f"(x{[t.numel() for t in self.kbt_off]}), rows <= {self.max_rows}")

    def args(self, runner: Any, n: int, q: int, num_reqs_padded: int, num_bt_rows: int, num_tokens_padded: int,
             idx_np: np.ndarray, entry: Any) -> tuple:
        import vllm.envs as envs

        bt = runner.block_tables
        ib = runner.input_buffers
        rs = runner.req_states
        ms = runner.model_state
        rope = getattr(ms, "rope_state", None)
        cap = entry.input_batch
        acc = ms.num_accepted_tokens_gpu
        return (
            torch.from_numpy(np.ascontiguousarray(idx_np[:n], dtype=np.int64)),
            n,
            q,
            num_reqs_padded,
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
            self.scratch_i32,
            self.scratch_i64,
            cap.idx_mapping,
            cap.expanded_idx_mapping,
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
            acc,
            ms._mamba_src_off_gpu,
            ms._mamba_state_idx_gpu,
            ms._mamba_src_col_gpu,
            ms._mamba_num_accepted_tokens_batch,
            builder_bufs(runner),
            self.aligned,
            self.mamba_groups,
            self.mamba_bs,
            self.gdn_ssi,
            self.gdn_slots,
            self.gdn_rows,
            self.build_index,
            self.masks,
            self.tok_idx,
            self.qsl,
            self.rslots,
            self.dummy,
            self.kbt,
            self.kbt_off,
            self.kbt_mul,
            self.kbt_group,
            self.kbt_cols,
        )

_BUFS: dict[int, list[torch.Tensor]] = {}

def builder_bufs(runner: Any) -> list[torch.Tensor]:

    bufs = _BUFS.get(id(runner))
    if bufs is None:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

        from vllm.v1.kv_cache_interface import MambaSpec

        seen: set[int] = set()
        keys: set[Any] = set()
        bufs = []
        for groups in runner.attn_groups:
            for g in groups:
                b = g.get_metadata_builder(0)
                t = getattr(b, "num_accepted_tokens", None) if isinstance(b, GDNAttentionMetadataBuilder) else None
                if not (isinstance(t, torch.Tensor) and t.is_cuda and getattr(b, "use_spec_decode", False)):
                    continue
                if getattr(b, "supports_update_block_table", False) and isinstance(g.kv_cache_spec, MambaSpec):
                    key = (g.kv_cache_spec, type(b))
                    if key in keys:
                        continue
                    keys.add(key)
                ptr = t.untyped_storage().data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    bufs.append(t)
        _BUFS[id(runner)] = bufs
        logger.info("q36 r5 steady prep: %d GDN builder accepted buffer(s), mamba prefix caching %s", len(bufs),
                    bool(getattr(runner.model_state, "prefix_caching", False)))
    return bufs

def common_args(runner: Any, n: int, idx_np: np.ndarray) -> tuple:

    bt = runner.block_tables
    ib = runner.input_buffers
    rs = runner.req_states
    ms = runner.model_state
    rope = getattr(ms, "rope_state", None)
    q = runner.decode_query_len
    pc = bool(getattr(ms, "prefix_caching", False))
    acc = getattr(ms, "num_accepted_tokens_gpu", None) if getattr(ms, "num_speculative_tokens", 0) > 0 else None
    return (
        torch.from_numpy(np.ascontiguousarray(idx_np[:n], dtype=np.int64)),
        n,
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
        acc,
        ms._mamba_src_off_gpu if (pc and acc is not None) else None,
        ms._mamba_state_idx_gpu if (pc and acc is not None) else None,
        ms._mamba_src_col_gpu if (pc and acc is not None) else None,
        getattr(ms, "_mamba_num_accepted_tokens_batch", None) if acc is not None else None,
        builder_bufs(runner) if acc is not None else [],
    )
