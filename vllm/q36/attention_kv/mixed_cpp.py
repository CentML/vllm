# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import functools
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_mixed_graphs as FG
from vllm.q36 import flags_r4_ttft as _R4T

logger = init_logger(__name__)

_TVM_FN_CACHE: dict[int, tuple[int, bool]] = {}
_TVM_IDS: tuple[int, int, int, int] | None = None
_LOGGED_ONCE = False

_DECLINES: dict[int, int] = {}
_DECLINE_TOTAL = [0]
_ENGAGED = [0]

def _engaged(kind: str) -> int:

    _ENGAGED[0] += 1
    n = _ENGAGED[0]
    if n & (n - 1) == 0 and n >= 64:
        logger.info("q36 port-kern: %d mixed steps replayed in C++ (last: %s); declines by site %s (total %d)", n,
                    kind, dict(_DECLINES), _DECLINE_TOTAL[0])
    return 2

def _why(site: int, rc: Any, detail: str = "") -> Any:
    n = _DECLINES.get(site, 0) + 1
    _DECLINES[site] = n
    _DECLINE_TOTAL[0] += 1
    t = _DECLINE_TOTAL[0]
    if n <= 3:
        logger.info("q36 port-kern: C++ mixed replay declined at mixed_cpp.py:%d (#%d) %s", site, n, detail)
    elif t & (t - 1) == 0 and t >= 64:
        logger.info("q36 port-kern: C++ mixed replay declines by site %s (total %d)", dict(_DECLINES), t)
    return rc

@functools.cache
def enabled() -> bool:
    return bool(FG.MIXED_CPP_DISPATCH)

def _fast_detail(st: Any, impl: Any, md: Any, fi_hooks: Any) -> str:

    if _DECLINE_TOTAL[0] > 4096:
        return ""
    try:
        pf = getattr(md, "prefill", None)
        kf = getattr(pf, "q36_kf", None)
        plan = fi_hooks.resolve_kf(kf) if kf is not None else None
        d = getattr(md, "decode", None)
        return (f"st={'set' if st else st} bmm1={impl.bmm1_scale} bmm2={impl.bmm2_scale} prefill={type(pf).__name__} "
                f"kf={type(plan).__name__} gen={fi_hooks._is_gen(plan) if plan is not None else None} "
                f"nd={int(md.num_decode_tokens)} decode={type(d).__name__} kernel={getattr(d, 'kernel', None)} "
                f"qpf={md.q_data_type_prefill} qdec={getattr(md, 'q_data_type_decode', None)}")
    except Exception as e:  # noqa: BLE001
        return f"detail error {e!r}"

def _layer_kv(layer: Any, fc: Any) -> Any:

    kv = layer.kv_cache
    if isinstance(kv, (list, tuple)):
        kv = kv[getattr(fc, "virtual_engine", 0)]
    return kv

_NOOP_LAYER_HOOKS: tuple | None = None

def _per_layer_noop(connector: Any) -> bool:

    global _NOOP_LAYER_HOOKS
    if _NOOP_LAYER_HOOKS is None:
        hooks = []
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

            hooks.append((OffloadingConnector.wait_for_layer_load, OffloadingConnector.save_kv_layer))
        except Exception:  # noqa: BLE001
            pass
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
                SimpleCPUOffloadConnector,
            )

            hooks.append((SimpleCPUOffloadConnector.wait_for_layer_load, SimpleCPUOffloadConnector.save_kv_layer))
        except Exception:  # noqa: BLE001
            pass
        _NOOP_LAYER_HOOKS = tuple(hooks)
    cls = type(connector)
    pair = (getattr(cls, "wait_for_layer_load", None), getattr(cls, "save_kv_layer", None))
    return pair in _NOOP_LAYER_HOOKS

def _tvm_type_ids() -> tuple[int, int, int, int]:
    global _TVM_IDS
    if _TVM_IDS is None:
        k_int, k_float, k_ptr, k_dlt = 1, 3, 4, 7
        try:
            import tvm_ffi.core as tfc

            ti = getattr(tfc, "TypeIndex", None)
            if ti is not None:
                k_int = int(getattr(ti, "kTVMFFIInt", 1))
                k_float = int(getattr(ti, "kTVMFFIFloat", 3))
                k_ptr = int(getattr(ti, "kTVMFFIOpaquePtr", 4))
                k_dlt = int(getattr(ti, "kTVMFFIDLTensorPtr", 7))
        except Exception:  # noqa: BLE001
            pass
        _TVM_IDS = (k_int, k_float, k_ptr, k_dlt)
    return _TVM_IDS

def _extract_tvm_fn(fn: Any) -> tuple[int, bool]:

    fid = id(fn)
    cached = _TVM_FN_CACHE.get(fid)
    if cached is not None:
        return cached

    engine = getattr(fn, "engine", None)
    fname = getattr(fn, "function_name", None)
    if engine is not None and fname:
        try:
            p = int(engine.lookup("__tvm_ffi_" + fname))
            if p:
                _TVM_FN_CACHE[fid] = (p, True)
                return p, True
        except Exception:  # noqa: BLE001
            pass

    for attr in ("__ctypes_handle__", "handle", "_handle"):
        h = getattr(fn, attr, None)
        if h is None:
            continue
        try:
            val = h() if callable(h) else h
            if isinstance(val, ctypes.c_void_p):
                p = int(val.value or 0)
            else:
                p = int(val)
            if p:
                _TVM_FN_CACHE[fid] = (p, False)
                return p, False
        except Exception:  # noqa: BLE001
            continue
    _TVM_FN_CACHE[fid] = (0, False)
    return 0, False

def _build_plan(capture: Any) -> tuple[list[int], list[tuple[str, torch.Tensor, torch.Tensor]]] | None:

    meta = getattr(capture, "_seg_meta", None)
    if not meta or len(meta) < 3 or len(meta) % 2 == 0:
        return _why(180, None)
    graph_execs: list[int] = []
    attn_layers: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for idx, entry in enumerate(meta):
        if idx % 2 == 0:
            if entry[0] != "graph":
                return _why(186, None)
            g = entry[1]
            raw_fn = getattr(g, "raw_cuda_graph_exec", None)
            if raw_fn is None:
                return _why(190, None)
            exec_ptr = int(raw_fn())
            if exec_ptr == 0:
                return _why(193, None)
            graph_execs.append(exec_ptr)
        else:
            if entry[0] != "eager" or entry[1] is None:
                return _why(197, None)
            fn_name, w_args, w_kwargs = entry[1]
            if fn_name != "unified_attention_with_output":
                return _why(200, None, f"eager break {fn_name!r} at segment {idx}")
            if len(w_args) < 5:
                return _why(202, None)
            out_scale = w_args[5] if len(w_args) > 5 else w_kwargs.get("output_scale")
            if out_scale is not None:
                return _why(205, None)
            query, output, layer_name = w_args[0], w_args[3], w_args[4]

            layer_name = getattr(layer_name, "value", layer_name)
            if not isinstance(query, torch.Tensor) or not isinstance(output, torch.Tensor) or not isinstance(layer_name, str):
                return _why(211, None, f"args {type(query).__name__} {type(output).__name__} "
                            f"{type(layer_name).__name__} at segment {idx}")
            attn_layers.append((layer_name, query, output))
    return graph_execs, attn_layers

def try_replay(capture: Any) -> int:

    plan = getattr(capture, "_q36_cpp_plan", False)
    if plan is False:
        plan = _build_plan(capture)
        capture._q36_cpp_plan = plan
    if plan is None:
        return _why(230, 0)

    from vllm.distributed.kv_transfer import has_kv_transfer_group
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.q36.attention_kv import fi_hooks, k8v4, ops as aops
    from vllm.q36.attention_kv.kf import runtime as kf_mod
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides as canon

    if not is_forward_context_available():
        return _why(239, 0)
    if kf_mod._POISON:
        return _why(241, 0)

    if has_kv_transfer_group():
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        if not _per_layer_noop(get_kv_transfer_group()):
            return _why(247, 0)

    fc = get_forward_context()
    attn_md = fc.attn_metadata
    if not isinstance(attn_md, dict):
        return _why(252, 0)
    sctx = fc.no_compile_layers
    graph_execs, attn_layers = plan
    first_name = attn_layers[0][0]
    md = attn_md.get(first_name)
    if md is None or getattr(md, "num_prefills", 0) <= 0:
        return _why(258, 0)
    first_layer = sctx.get(first_name)
    if first_layer is None:
        return _why(261, 0)
    impl = getattr(first_layer, "impl", None)
    hooks = getattr(impl, "_q36", None) if impl is not None else None
    if hooks is None:
        return _why(265, 0)

    single_store = getattr(first_layer, "_q36_k8v4", "") == "single"
    aops.ensure()
    if not hasattr(torch.ops.q36_ops, "attn_mixed_replay"):
        return _why(270, 0)

    capture.segments[0]()
    return _replay_after_g0(
        graph_execs[1:], attn_layers, fc, attn_md, sctx, md, first_layer, impl, hooks,
        single_store, fi_hooks, k8v4, aops, kf_mod, canon, 1,
    )

def _replay_after_g0(
    graph_execs, attn_layers, fc, attn_md, sctx, md, first_layer, impl, hooks,
    single_store, fi_hooks, k8v4, aops, kf_mod, canon, fallback: int,
) -> int:
    global _LOGGED_ONCE
    if single_store:
        n_dec, n_pre = int(md.num_decodes), int(md.num_prefills)
        ndt, npt = int(md.num_decode_tokens), int(md.num_prefill_tokens)
        img = getattr(md, "q36_img", None)
        if img is None or img.first != n_dec or md.prefill is None:
            return _why(290, fallback)
        kf_plan = fi_hooks.resolve_kf(getattr(md.prefill, "q36_kf", None))
        if kf_plan is None or fi_hooks._is_gen(kf_plan):
            return _why(293, fallback)
        kf_rt = kf_mod.get_runtime(attn_layers[0][1].device)
        if kf_rt is None:
            return _why(296, fallback)
        bmm1, bmm2 = float(impl.scale), 1.0
        precise = kf_rt.force_precise or bmm1 > kf_mod._UNIT_BMM1 or bmm2 > 1.0
        kf_fn = kf_rt.compiled.get(kf_plan.precise_variant if precise else kf_plan.variant)
        if kf_fn is None:
            return _why(301, fallback)
        kf_fn_ptr, kf_safe = _extract_tvm_fn(kf_fn)
        if kf_fn_ptr == 0:
            return _why(304, fallback)
        sc = k8v4.state(attn_layers[0][1].device)
        kv_img = sc.kv_view()
        st_die = hooks.die.state() if n_dec > 0 else None
        dec = md.decode if n_dec > 0 else None
        if n_dec > 0 and (dec is None or md.q36_qo_indptr is None or getattr(dec, "block_tables", None) is None):
            return _why(310, fallback)
        max_q = max(1, int(dec.q_len_per_req)) if n_dec > 0 else 1
        if n_dec > 0 and max_q > aops.DL_MAX_Q_LEN:
            return _why(313, fallback)

        q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l = [], [], [], [], [], [], []
        pb = 0
        for lname, q_t, o_t in attn_layers:
            if attn_md.get(lname) is not md:
                return _why(319, fallback)
            layer = sctx.get(lname)
            if layer is None or getattr(layer, "_q36_k8v4", "") != "single":
                return _why(322, fallback)
            kv_raw = _layer_kv(layer, fc)
            kp, v4, lpb = k8v4.pool_views(kv_raw)
            if pb == 0:
                pb = lpb
            elif pb != lpb:
                return _why(328, fallback)
            pq = q_t[ndt : ndt + npt]
            po = o_t[ndt : ndt + npt]
            if not po.is_contiguous():
                return _why(332, fallback)
            q_pre.append(pq)
            o_pre.append(po.view(npt, 16, 256))
            kv_pre.append(kv_img)
            kv_dec.append(kp)
            v4_l.append(v4)
            if n_dec > 0:
                q_dec.append(q_t[:ndt])
                o_dec.append(o_t.view(o_t.shape[0], -1)[:ndt])
        if not hooks._scales_checked:
            hooks.check_unit_scales(first_layer)
            hooks._scales_checked = True
        ti = _tvm_type_ids()
        ok = bool(torch.ops.q36_ops.attn_mixed_replay(
            graph_execs, q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l,
            kf_fn_ptr, kf_safe, ti[0], ti[1], ti[2], ti[3],
            kf_plan.block_tables, kf_plan.plan, kf_plan.bins, kf_plan.po, kf_plan.pml, kf_plan.mrg, kf_plan.mbin,
            int(kf_rt.cnt_base), bmm1 * kf_rt.k.LOG2E, bmm2, int(kf_plan.nwork), int(kf_plan.nslot),
            n_dec,
            dec.block_tables if n_dec > 0 else None,
            dec.seq_lens if n_dec > 0 else None,
            md.q36_qo_indptr[: n_dec + 1] if n_dec > 0 else None,
            st_die.sm_die if st_die is not None else None,
            hooks.ws if n_dec > 0 else None,
            max_q, 0, int(st_die.stripe_pages) if st_die is not None else 1, 1, False,
            aops.SOFTMAX_SCALE, True, pb, bool(hooks.dl_pdl), bool(hooks.dl_const),
            True, sc.scratch, img.pt, md.q36_block_table, md.q36_seq_lens, md.q36_qo_indptr,
            n_dec, n_dec + n_pre, int(img.max_pages), pb, bool(hooks.image_pdl),
        ))
        if ok and not _LOGGED_ONCE:
            _LOGGED_ONCE = True
            logger.info("q36 port-kern: C++ mixed replay engaged (single-store, %d tail graphs + %d attn layers)",
                        len(graph_execs), len(attn_layers))
        return _engaged("cpp") if ok else _why(365, fallback)

    st = getattr(md, "_q36_fast", None)
    if st is None:
        st = hooks._fast_state(impl, md)
        md._q36_fast = st if st is not None else False
    if not st:
        return _why(373, fallback, _fast_detail(st, impl, md, fi_hooks))
    if impl.bmm1_scale is None or impl.bmm2_scale is None:
        return _why(375, fallback, _fast_detail(st, impl, md, fi_hooks))
    nd, na, kf_plan, _, order, fp8, kf_rt, _ = st
    if fi_hooks._is_gen(kf_plan):
        return _why(378, fallback)
    n_dec = int(md.num_decodes) if nd else 0
    dec = md.decode if nd else None
    if nd:

        if not hooks.die_attn or n_dec < hooks.min_decoders or dec is None or dec.q_len_per_req > 8 or md.q36_qo_indptr is None:

            if _gen_enabled():
                return _replay_gen(graph_execs, attn_layers, fc, attn_md, sctx, md, impl, st, fi_hooks, kf_mod,
                                   canon, fallback)
            return _why(388, fallback)
    bmm1, bmm2 = float(impl.bmm1_scale), float(impl.bmm2_scale)
    precise = kf_rt.force_precise or bmm1 > kf_mod._UNIT_BMM1 or bmm2 > 1.0
    kf_fn = kf_rt.compiled.get(kf_plan.precise_variant if precise else kf_plan.variant)
    if kf_fn is None:
        return _why(393, fallback)
    kf_fn_ptr, kf_safe = _extract_tvm_fn(kf_fn)
    if kf_fn_ptr == 0:
        return _why(396, fallback)

    q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l = [], [], [], [], [], [], []
    has_v4: bool | None = None
    for lname, q_t, o_t in attn_layers:
        if attn_md.get(lname) is not md:
            return _why(402, fallback)
        layer = sctx.get(lname)
        if layer is None or getattr(layer, "_q36_kv4", False):
            return _why(405, fallback)
        if q_t.dtype != fp8 or o_t.dtype != torch.bfloat16:
            return _why(407, fallback)
        kv_raw = _layer_kv(layer, fc)
        kvc = layer.__dict__.get("_q36_kvp")
        if kvc is None or kvc[0] is not kv_raw:
            kv = kv_raw.view(fp8) if kv_raw.dtype == torch.uint8 else kv_raw
            kvp = canon(kv.permute(*order))
            kvc = layer.__dict__["_q36_kvp"] = (kv_raw, kvp, kvp.split(impl.head_size, dim=-1),
                                                kf_mod.kf_supported_kv(kvp), kv)
        if not kvc[3]:
            return _why(416, fallback)
        q_pre.append(canon(q_t[:na][nd:]))
        o_pre.append(o_t[:na][nd:].view(na - nd, 16, 256))
        kv_pre.append(kvc[1])
        if nd:
            q_dec.append(canon(q_t[:nd]))
            o_dec.append(o_t[:nd])
            kv_dec.append(kvc[4])
            v4 = getattr(layer, "_q36_v4_cache", None)
            if has_v4 is None:
                has_v4 = v4 is not None
            elif has_v4 != (v4 is not None):
                return _why(428, fallback)
            if v4 is not None:
                v4_l.append(v4)

    if nd and not hooks._scales_checked:
        hooks.check_unit_scales(first_layer)
        hooks._scales_checked = True
    st_die = hooks.die.state() if nd else None
    ti = _tvm_type_ids()
    ok = bool(torch.ops.q36_ops.attn_mixed_replay(
        graph_execs, q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l,
        kf_fn_ptr, kf_safe, ti[0], ti[1], ti[2], ti[3],
        kf_plan.block_tables, kf_plan.plan, kf_plan.bins, kf_plan.po, kf_plan.pml, kf_plan.mrg, kf_plan.mbin,
        int(kf_rt.cnt_base), bmm1 * kf_rt.k.LOG2E, bmm2, int(kf_plan.nwork), int(kf_plan.nslot),
        n_dec,
        dec.block_tables if nd else None,
        dec.seq_lens if nd else None,
        md.q36_qo_indptr[: n_dec + 1] if nd else None,
        st_die.sm_die if st_die is not None else None,
        hooks.ws if nd else None,
        int(dec.q_len_per_req) if nd else 1, 0, int(st_die.stripe_pages) if st_die is not None else 1, 1, False,
        aops.SOFTMAX_SCALE, False, 0, bool(hooks.dl_pdl), bool(hooks.dl_const),
        False, None, None, None, None, None, 0, 0, 0, 0, False,
    ))
    if ok and not _LOGGED_ONCE:
        _LOGGED_ONCE = True
        logger.info("q36 port-kern: C++ mixed replay engaged (dual/fp8, %d tail graphs + %d attn layers)",
                    len(graph_execs), len(attn_layers))
    return _engaged("cpp") if ok else _why(456, fallback)

_GEN_STATS = {"steps": 0, "declined": 0}

@functools.cache
def _gen_enabled() -> bool:
    return bool(_R4T.MIXED_CPP_GEN)

class _RecordDecode:

    def __init__(self, real: Any) -> None:
        self.mod = real()
        self.fn = self.mod.trtllm_paged_attention_decode
        self.args: list | None = None

    def __call__(self) -> Any:
        return self

    def trtllm_paged_attention_decode(self, *args: Any) -> None:
        self.args = list(args)

def _record_decode(fib: Any, kw: dict) -> tuple[Any, list] | None:
    import flashinfer.decode as fid

    real = fid.get_trtllm_gen_fmha_module
    rec = _RecordDecode(real)
    fid.get_trtllm_gen_fmha_module = rec
    try:
        fib.trtllm_batch_decode_with_kv_cache(**kw)
    finally:
        fid.get_trtllm_gen_fmha_module = real
    if rec.args is None:
        return None
    return rec.fn, rec.args

def _gen_template(args: list) -> tuple[list[int], list[int], list[float], list[torch.Tensor], list[int]] | None:

    import numpy as np

    kinds: list[int] = []
    ivals: list[int] = []
    fvals: list[float] = []
    tensors: list[torch.Tensor] = []
    tidx: list[int] = []
    for a in args:
        k, iv, fv, ti = 0, 0, 0.0, -1
        if a is None:
            k = 0
        elif isinstance(a, (bool, np.bool_)):
            k, iv = 2, int(bool(a))
        elif isinstance(a, (int, np.integer)):
            k, iv = 1, int(a)
        elif isinstance(a, (float, np.floating)):
            k, fv = 3, float(a)
        elif isinstance(a, torch.Tensor):
            k, ti = 4, len(tensors)
            tensors.append(a)
        else:
            return None
        kinds.append(k)
        ivals.append(iv)
        fvals.append(fv)
        tidx.append(ti)
    return kinds, ivals, fvals, tensors, tidx

def _replay_gen(graph_execs, attn_layers, fc, attn_md, sctx, md, impl, st, fi_hooks, kf_mod, canon,
                fallback: int) -> int:

    global _LOGGED_ONCE
    from vllm.q36.mixed_step import w3
    from vllm.v1.attention.backends import flashinfer as fib

    nd, na, kf_plan, dec, order, fp8, kf_rt, trtllm_ws = st
    if dec is None or trtllm_ws is None or not hasattr(torch.ops.q36_ops, "attn_mixed_replay_gen"):
        return _why(541, fallback)
    bt, sl, max_seq, q_len, max_q, cu, sm, layout = dec
    if not w3._prepare_ok(impl, layout):
        return _why(544, fallback)
    bmm1, bmm2 = impl.bmm1_scale, impl.bmm2_scale
    cnt = impl._multi_ctas_kv_counter_buffer
    precise = kf_rt.force_precise or float(bmm1) > kf_mod._UNIT_BMM1 or float(bmm2) > 1.0
    kf_fn = kf_rt.compiled.get(kf_plan.precise_variant if precise else kf_plan.variant)
    if kf_fn is None:
        return _why(550, fallback)
    kf_fn_ptr, kf_safe = _extract_tvm_fn(kf_fn)
    if kf_fn_ptr == 0:
        return _why(553, fallback)

    q_pre, o_pre, kv_pre, q_dec, o_dec, k_dec, v_dec = [], [], [], [], [], [], []
    for lname, q_t, o_t in attn_layers:
        if attn_md.get(lname) is not md:
            return _why(558, fallback)
        layer = sctx.get(lname)
        if layer is None or getattr(layer, "_q36_kv4", False):
            return _why(561, fallback)
        li = layer.impl

        if li.bmm1_scale != bmm1 or li.bmm2_scale != bmm2 or li._multi_ctas_kv_counter_buffer is not cnt:
            return _why(565, fallback)
        if q_t.dtype != fp8 or o_t.dtype != torch.bfloat16:
            return _why(567, fallback)
        kv_raw = _layer_kv(layer, fc)
        kvc = layer.__dict__.get("_q36_kvp")
        if kvc is None or kvc[0] is not kv_raw:
            kv = kv_raw.view(fp8) if kv_raw.dtype == torch.uint8 else kv_raw
            kvp = canon(kv.permute(*order))
            kvc = layer.__dict__["_q36_kvp"] = (kv_raw, kvp, kvp.split(li.head_size, dim=-1),
                                                kf_mod.kf_supported_kv(kvp), kv)
        if not kvc[3]:
            return _why(576, fallback)
        q_pre.append(canon(q_t[:na][nd:]))
        o_pre.append(o_t[:na][nd:].view(na - nd, 16, 256))
        kv_pre.append(kvc[1])
        q_dec.append(canon(q_t[:nd]))
        o_dec.append(o_t[:na][:nd])
        k_dec.append(kvc[2][0])
        v_dec.append(kvc[2][1])

    kw = dict(
        query=q_dec[0], kv_cache=(k_dec[0], v_dec[0]), workspace_buffer=trtllm_ws, block_tables=bt, seq_lens=sl,
        max_seq_len=max_seq, bmm1_scale=bmm1, bmm2_scale=bmm2, window_left=impl.window_left, sinks=impl.sinks,
        o_sf_scale=impl.o_sf_scale, out=o_dec[0], kv_layout=layout, backend=impl._paged_backend, q_len_per_req=q_len,
        max_q_len=max_q, cum_seq_lens_q=cu, kv_cache_sf=None, lse=None,
        return_lse=impl.need_to_return_lse_for_decode, multi_ctas_kv_counter_buffer=cnt,
    )
    if sm is not None:
        fi_hooks.set_decode_sm_count(sm)
    try:
        rec = _record_decode(fib, kw)
    finally:
        if sm is not None:
            fi_hooks.set_decode_sm_count(None)
    if rec is None:
        return _why(601, fallback)
    gen_fn, args = rec
    if not (args[w3._I_OUT] is o_dec[0] and args[w3._I_Q] is q_dec[0] and args[w3._I_K] is k_dec[0]
            and args[w3._I_V] is v_dec[0] and args[w3._I_BMM1] == bmm1 and args[w3._I_BMM2] == bmm2):
        return _why(605, fallback)
    tpl = _gen_template(args)
    if tpl is None:
        return _why(608, fallback)
    gen_fn_ptr, gen_safe = _extract_tvm_fn(gen_fn)
    if gen_fn_ptr == 0:
        return _why(611, fallback)
    kinds, ivals, fvals, tensors, tidx = tpl
    ti = _tvm_type_ids()
    ok = bool(torch.ops.q36_ops.attn_mixed_replay_gen(
        graph_execs, q_pre, o_pre, kv_pre, q_dec, o_dec, k_dec, v_dec,
        kf_fn_ptr, kf_safe, ti[0], ti[1], ti[2], ti[3],
        kf_plan.block_tables, kf_plan.plan, kf_plan.bins, kf_plan.po, kf_plan.pml, kf_plan.mrg, kf_plan.mbin,
        int(kf_rt.cnt_base), float(bmm1) * kf_rt.k.LOG2E, float(bmm2), int(kf_plan.nwork), int(kf_plan.nslot),
        gen_fn_ptr, gen_safe, 0, 2, kinds, ivals, fvals, tensors, tidx,
        w3._I_OUT, w3._I_Q, w3._I_K, w3._I_V,
    ))
    if not ok:
        return _why(623, fallback)
    kf_rt.stats["launches"] += len(attn_layers)
    _GEN_STATS["steps"] += 1
    if _GEN_STATS["steps"] == 1:
        logger.info("q36 r4-ttft: C++ mixed replay engaged with trtllm-gen decode (%d tail graphs + %d attn layers, "
                    "%d decode rows, %d decode op args)", len(graph_execs), len(attn_layers), nd, len(args))
    return _engaged("cpp-gen")

