# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import functools
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_mixed_graphs as FG

logger = init_logger(__name__)

_TVM_FN_CACHE: dict[int, tuple[int, bool]] = {}
_TVM_IDS: tuple[int, int, int, int] | None = None
_LOGGED_ONCE = False

@functools.cache
def enabled() -> bool:
    return bool(FG.MIXED_CPP_DISPATCH)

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
        return None
    graph_execs: list[int] = []
    attn_layers: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for idx, entry in enumerate(meta):
        if idx % 2 == 0:
            if entry[0] != "graph":
                return None
            g = entry[1]
            raw_fn = getattr(g, "raw_cuda_graph_exec", None)
            if raw_fn is None:
                return None
            exec_ptr = int(raw_fn())
            if exec_ptr == 0:
                return None
            graph_execs.append(exec_ptr)
        else:
            if entry[0] != "eager" or entry[1] is None:
                return None
            fn_name, w_args, w_kwargs = entry[1]
            if fn_name != "unified_attention_with_output":
                return None
            if len(w_args) < 5:
                return None
            out_scale = w_args[5] if len(w_args) > 5 else w_kwargs.get("output_scale")
            if out_scale is not None:
                return None
            query, output, layer_name = w_args[0], w_args[3], w_args[4]
            if not isinstance(query, torch.Tensor) or not isinstance(output, torch.Tensor) or not isinstance(layer_name, str):
                return None
            attn_layers.append((layer_name, query, output))
    return graph_execs, attn_layers

def try_replay(capture: Any) -> int:

    plan = getattr(capture, "_q36_cpp_plan", False)
    if plan is False:
        plan = _build_plan(capture)
        capture._q36_cpp_plan = plan
    if plan is None:
        return 0

    from vllm.distributed.kv_transfer import has_kv_transfer_group
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.q36.attention_kv import fi_hooks, k8v4, ops as aops
    from vllm.q36.attention_kv.kf import runtime as kf_mod
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides as canon

    if not is_forward_context_available():
        return 0
    if kf_mod._POISON:
        return 0

    if has_kv_transfer_group():
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.q36.kv_capacity.host_tier import whole_step_connector_ok

        if not whole_step_connector_ok(get_kv_transfer_group()):
            return 0

    fc = get_forward_context()
    attn_md = fc.attn_metadata
    if not isinstance(attn_md, dict):
        return 0
    sctx = fc.no_compile_layers
    graph_execs, attn_layers = plan
    first_name = attn_layers[0][0]
    md = attn_md.get(first_name)
    if md is None or getattr(md, "num_prefills", 0) <= 0:
        return 0
    first_layer = sctx.get(first_name)
    if first_layer is None:
        return 0
    impl = getattr(first_layer, "impl", None)
    hooks = getattr(impl, "_q36", None) if impl is not None else None
    if hooks is None:
        return 0

    single_store = getattr(first_layer, "_q36_k8v4", "") == "single"
    aops.ensure()
    if not hasattr(torch.ops.q36_ops, "attn_mixed_replay"):
        return 0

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
            return fallback
        kf_plan = fi_hooks.resolve_kf(getattr(md.prefill, "q36_kf", None))
        if kf_plan is None or fi_hooks._is_gen(kf_plan):
            return fallback
        kf_rt = kf_mod.get_runtime(attn_layers[0][1].device)
        if kf_rt is None:
            return fallback
        bmm1, bmm2 = float(impl.scale), 1.0
        precise = kf_rt.force_precise or bmm1 > kf_mod._UNIT_BMM1 or bmm2 > 1.0
        kf_fn = kf_rt.compiled.get(kf_plan.precise_variant if precise else kf_plan.variant)
        if kf_fn is None:
            return fallback
        kf_fn_ptr, kf_safe = _extract_tvm_fn(kf_fn)
        if kf_fn_ptr == 0:
            return fallback
        sc = k8v4.state(attn_layers[0][1].device)
        kv_img = sc.kv_view()
        st_die = hooks.die.state() if n_dec > 0 else None
        dec = md.decode if n_dec > 0 else None
        if n_dec > 0 and (dec is None or md.q36_qo_indptr is None or getattr(dec, "block_tables", None) is None):
            return fallback
        max_q = max(1, int(dec.q_len_per_req)) if n_dec > 0 else 1
        if n_dec > 0 and max_q > aops.DL_MAX_Q_LEN:
            return fallback

        q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l = [], [], [], [], [], [], []
        pb = 0
        for lname, q_t, o_t in attn_layers:
            if attn_md.get(lname) is not md:
                return fallback
            layer = sctx.get(lname)
            if layer is None or getattr(layer, "_q36_k8v4", "") != "single":
                return fallback
            kv_raw = layer.kv_cache[fc.virtual_engine]
            kp, v4, lpb = k8v4.pool_views(kv_raw)
            if pb == 0:
                pb = lpb
            elif pb != lpb:
                return fallback
            pq = q_t[ndt : ndt + npt]
            po = o_t[ndt : ndt + npt]
            if not po.is_contiguous():
                return fallback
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
        return 2 if ok else fallback

    st = getattr(md, "_q36_fast", None)
    if st is None:
        st = hooks._fast_state(impl, md)
        md._q36_fast = st if st is not None else False
    if not st or impl.bmm1_scale is None or impl.bmm2_scale is None:
        return fallback
    nd, na, kf_plan, _, order, fp8, kf_rt, _ = st
    if fi_hooks._is_gen(kf_plan):
        return fallback
    n_dec = int(md.num_decodes) if nd else 0
    dec = md.decode if nd else None
    if nd:

        if not hooks.die_attn or n_dec < hooks.min_decoders or dec is None or dec.q_len_per_req > 8 or md.q36_qo_indptr is None:
            return fallback
    bmm1, bmm2 = float(impl.bmm1_scale), float(impl.bmm2_scale)
    precise = kf_rt.force_precise or bmm1 > kf_mod._UNIT_BMM1 or bmm2 > 1.0
    kf_fn = kf_rt.compiled.get(kf_plan.precise_variant if precise else kf_plan.variant)
    if kf_fn is None:
        return fallback
    kf_fn_ptr, kf_safe = _extract_tvm_fn(kf_fn)
    if kf_fn_ptr == 0:
        return fallback

    q_pre, o_pre, kv_pre, q_dec, o_dec, kv_dec, v4_l = [], [], [], [], [], [], []
    has_v4: bool | None = None
    for lname, q_t, o_t in attn_layers:
        if attn_md.get(lname) is not md:
            return fallback
        layer = sctx.get(lname)
        if layer is None or getattr(layer, "_q36_kv4", False):
            return fallback
        if q_t.dtype != fp8 or o_t.dtype != torch.bfloat16:
            return fallback
        kv_raw = layer.kv_cache[fc.virtual_engine]
        kvc = layer.__dict__.get("_q36_kvp")
        if kvc is None or kvc[0] is not kv_raw:
            kv = kv_raw.view(fp8) if kv_raw.dtype == torch.uint8 else kv_raw
            kvp = canon(kv.permute(*order))
            kvc = layer.__dict__["_q36_kvp"] = (kv_raw, kvp, kvp.split(impl.head_size, dim=-1),
                                                kf_mod.kf_supported_kv(kvp), kv)
        if not kvc[3]:
            return fallback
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
                return fallback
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
    return 2 if ok else fallback
