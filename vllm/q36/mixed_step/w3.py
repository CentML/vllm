# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_early_stats = {"submitted": 0, "skipped": 0}

def _r6_kf_early() -> bool:
    from vllm.q36.flags_r6_prefill import R6_PREFILL_KF_EARLY

    return bool(R6_PREFILL_KF_EARLY)

def kf_submit_early(runner: Any, bs: Any) -> None:

    from vllm.q36.attention_kv.kf.runtime import get_runtime

    rt = get_runtime(runner.device)

    if rt is None and _r6_kf_early():
        from vllm.q36.attention_kv.kf.tp4 import get_runtime as _tp4_runtime

        rt = _tp4_runtime(runner.device)
    if rt is None or rt._amod is None:
        return
    nst = bs.num_scheduled_tokens
    n = int(nst.shape[0])
    big = np.flatnonzero(nst > runner.decode_query_len)
    if big.size == 0:
        _early_stats["skipped"] += 1
        return
    first = int(big[0])
    q = nst[first:n]
    kv = runner.req_states.num_computed_tokens_np[bs.idx_mapping_np[first:n]] + q
    rt.submit_early(q.tolist(), kv.tolist())
    _early_stats["submitted"] += 1
    k = _early_stats["submitted"]
    if k == 1:
        logger.info("q36 w3-mixed-host: first early KF plan submitted (%d prefill rows, %d tokens)", n - first,
                    int(q.sum()))
    elif k & (k - 1) == 0 and k >= 64:
        logger.info("q36 w3-mixed-host: %d early KF plans submitted; KF stats %s", k,
                    {x: rt.stats.get(x) for x in ("plans", "early_hit", "early_miss", "early_wait")})

class AdmissionWrites:

    def __init__(self, runner: Any) -> None:
        from vllm.v1.worker.gpu.buffer_utils import FusedStagedWriter

        rs = runner.req_states
        bt = runner.block_tables
        self.rs = rs
        self.bt = bt
        self.tensors = [*bt.block_tables, rs.total_len, rs.all_token_ids, rs.num_computed_tokens]
        for t in self.tensors:
            assert t.dtype == torch.int32, t.dtype
        dev = bt.device
        self.ptrs = torch.tensor([t.gpu.data_ptr() for t in self.tensors], dtype=torch.uint64, device=dev)
        self.strides = torch.tensor([t.gpu.stride(0) for t in self.tensors], dtype=torch.int64, device=dev)
        self.writer = FusedStagedWriter(dev, (len(bt.block_tables) + 3) * bt.max_num_reqs)
        self.pending = False
        self.steps = 0

    def stage_host(self) -> None:

        rs = self.rs
        rs.prompt_len.copy_to_uva()
        rs.prefill_len.copy_to_uva()
        self.pending = True

    def apply(self) -> None:

        bt = self.bt
        if not self.pending or bt.num_kv_cache_groups == 0:
            if self.pending:
                self.rs.total_len.apply_write()
                self.rs.all_token_ids.apply_write()
                self.rs.num_computed_tokens.apply_write()
                self.pending = False
            bt.apply_staged_writes()
            return
        self.pending = False
        self.writer.apply(self.tensors, self.ptrs, self.strides)
        bt.num_blocks.copy_to_uva()
        self.steps += 1
        if self.steps == 1:
            logger.info("q36 w3-mixed-host: admission writes fused (%d block-table sets + 3 request-state tensors, "
                        "one launch)", len(bt.block_tables))

_I_OUT, _I_Q, _I_K, _I_V, _I_CNT, _I_BMM1, _I_BMM2 = 0, 2, 3, 4, 6, 11, 12
_prep_stats = {"steps": 0, "layers": 0, "captured": 0, "declined": 0}

class _Capture:

    def __init__(self, real: Any) -> None:
        self.real = real
        self.mod = real()
        self.fn = self.mod.trtllm_paged_attention_decode
        self.args: list | None = None

    def __call__(self) -> Any:
        return self

    def trtllm_paged_attention_decode(self, *args: Any) -> Any:
        self.args = list(args)
        return self.fn(*args)

def _capture_decode(fib: Any, call_kwargs: dict) -> tuple[Any, list] | None:

    import flashinfer.decode as fid

    real = fid.get_trtllm_gen_fmha_module
    cap = _Capture(real)
    fid.get_trtllm_gen_fmha_module = cap
    try:
        fib.trtllm_batch_decode_with_kv_cache(**call_kwargs)
    finally:
        fid.get_trtllm_gen_fmha_module = real
    if cap.args is None:
        return None
    return cap.fn, cap.args

def mixed_fast_prepared(hooks: Any, impl: Any, layer: Any, query: torch.Tensor, kv_cache: torch.Tensor, md: Any,
                        output: torch.Tensor) -> bool:

    w = md.__dict__.get("_q36_w3")
    if w is None:
        st = getattr(md, "_q36_fast", None)
        if st is None:
            st = hooks._fast_state(impl, md)
            md._q36_fast = st if st is not None else False
        w = md._q36_w3 = {"st": st, "dec": None, "use_dl": None}
        _prep_stats["steps"] += 1
    st = w["st"]
    if not st or impl.bmm1_scale is None or impl.bmm2_scale is None:
        return False
    if getattr(layer, "_q36_kv4", False):
        return False
    nd, na, plan, dec, order, fp8, kf_rt, trtllm_ws = st
    from vllm.q36.attention_kv.fi_hooks import _is_gen, set_decode_sm_count
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides as canon

    kvc = layer.__dict__.get("_q36_kvp")
    if kvc is None or kvc[0] is not kv_cache:
        kv = kv_cache.view(fp8) if kv_cache.dtype == torch.uint8 else kv_cache
        kvp = canon(kv.permute(*order))
        from vllm.q36.attention_kv.kf.runtime import kf_supported_kv

        kvc = layer.__dict__["_q36_kvp"] = (kv_cache, kvp, kvp.split(impl.head_size, dim=-1), kf_supported_kv(kvp),
                                            kv)
    kvp, kv_tuple = kvc[1], kvc[2]
    if query.dtype != fp8 or output.dtype != torch.bfloat16:
        return False
    q = query[:na]
    out = output[:na]
    if _is_gen(plan):
        hooks._gen_prefill(impl, canon(q[nd:]), kv_tuple, out[nd:].view(na - nd, 16, 256), md, plan)
    elif not kvc[3] or not _kf_launch(kf_rt, plan, canon(q[nd:]), kvp, out[nd:].view(na - nd, 16, 256),
                                         impl.bmm1_scale, impl.bmm2_scale):
        return False
    _prep_stats["layers"] += 1
    if not nd:
        hooks.stats["fast"] = hooks.stats.get("fast", 0) + 1
        return True
    dq = canon(query[:nd])
    if w["use_dl"] is not False:
        if hooks.decode(layer, dq, kvc[4], md, out[:nd]):
            w["use_dl"] = True
            hooks.stats["fast"] = hooks.stats.get("fast", 0) + 1
            return True
        w["use_dl"] = False
    od = out[:nd]
    k_cache, v_cache = kv_tuple
    d = w["dec"]
    if d is not None:
        fn, args = d
        args = list(args)
        args[_I_OUT], args[_I_Q], args[_I_K], args[_I_V] = od, dq, k_cache, v_cache
        args[_I_BMM1], args[_I_BMM2] = impl.bmm1_scale, impl.bmm2_scale
        if impl._multi_ctas_kv_counter_buffer is not None:
            args[_I_CNT] = impl._multi_ctas_kv_counter_buffer
        fn(*args)
        hooks.stats["fast"] = hooks.stats.get("fast", 0) + 1
        return True
    from vllm.v1.attention.backends import flashinfer as fib

    (bt, sl, max_seq, q_len, max_q, cu, sm, layout) = dec
    kw = dict(
        query=dq, kv_cache=kv_tuple, workspace_buffer=trtllm_ws, block_tables=bt, seq_lens=sl, max_seq_len=max_seq,
        bmm1_scale=impl.bmm1_scale, bmm2_scale=impl.bmm2_scale, window_left=impl.window_left, sinks=impl.sinks,
        o_sf_scale=impl.o_sf_scale, out=od, kv_layout=layout, backend=impl._paged_backend, q_len_per_req=q_len,
        max_q_len=max_q, cum_seq_lens_q=cu, kv_cache_sf=None, lse=None,
        return_lse=impl.need_to_return_lse_for_decode,
        multi_ctas_kv_counter_buffer=impl._multi_ctas_kv_counter_buffer,
    )
    if sm is not None:
        set_decode_sm_count(sm)
    try:
        cap = _capture_decode(fib, kw) if _prepare_ok(impl, layout) else None
        if cap is None:
            if w["dec"] is None and not w.get("tried"):
                _prep_stats["declined"] += 1
            w["tried"] = True
        else:
            fn, args = cap
            ok = (args[_I_OUT] is od and args[_I_Q] is dq and args[_I_K] is k_cache and args[_I_V] is v_cache
                  and args[_I_BMM1] == impl.bmm1_scale and args[_I_BMM2] == impl.bmm2_scale)
            if ok:
                w["dec"] = (fn, args)
                _prep_stats["captured"] += 1
                if _prep_stats["captured"] == 1:
                    logger.info("q36 w3-mixed-host: prepared mixed-step decode launch (trtllm-gen, %d args, %d "
                                "decode rows)", len(args), nd)
            else:
                _prep_stats["declined"] += 1
                w["tried"] = True
    finally:
        if sm is not None:
            set_decode_sm_count(None)
    hooks.stats["fast"] = hooks.stats.get("fast", 0) + 1
    return True

def _prepare_ok(impl: Any, layout: str) -> bool:

    return (
        layout == "HND"
        and impl.sinks is None
        and impl.o_sf_scale is None
        and not impl.need_to_return_lse_for_decode
        and isinstance(impl.bmm1_scale, float)
        and isinstance(impl.bmm2_scale, float)
    )

def _kf_launch(rt: Any, plan: Any, q: torch.Tensor, kv: torch.Tensor, out: torch.Tensor, bmm1: float,
               bmm2: float) -> bool:

    from vllm.q36.attention_kv.kf import runtime as kfrt

    if kfrt._POISON:
        return rt.launch(plan, q, kv, out, bmm1, bmm2)
    precise = rt.force_precise or bmm1 > kfrt._UNIT_BMM1 or bmm2 > 1.0
    fn = rt.compiled.get(plan.precise_variant if precise else plan.variant)
    if fn is None:
        return False
    h = torch._C._cuda_getCurrentRawStream(q.device.index)
    stream = rt._cu_streams.get(h)
    if stream is None:
        import cuda.bindings.driver as cuda

        stream = rt._cu_streams[h] = cuda.CUstream(h)
    fn(q, kv, plan.block_tables, out, plan.plan, plan.bins, plan.po, plan.pml,
       plan.mrg, plan.mbin, rt.cnt_base, float(bmm1) * rt.k.LOG2E,
       float(bmm2), plan.nwork, plan.nslot, stream)
    rt.stats["launches"] += 1
    return True

def stats() -> dict[str, Any]:
    return {"kf_early": dict(_early_stats), "attn_prepared": dict(_prep_stats)}
