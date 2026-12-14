# SPDX-License-Identifier: Apache-2.0

import dataclasses
from typing import Any

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.q36.gdn import ops as gops
from vllm.q36.gdn import runtime as grt
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.q36 import flags_r4_base as _R4

_GDN_SMALL_R8C4 = bool(_R4.GDN_SMALL_R8C4)

_LEAN: Any = None

def _lean():
    global _LEAN
    if _LEAN is None:
        from vllm.q36 import flags_mixed_step as FM

        if FM.GDN_MIXED_LEAN.get():
            from vllm.q36.mixed_step.gdn_prefill import LeanGdnPrefill

            _LEAN = LeanGdnPrefill(slot=bool(FM.GDN_MIXED_SLOT.get()), q36_norm=bool(FM.GDN_MIXED_Q36NORM.get()))
        else:
            _LEAN = False
    return _LEAN or None

def _lean_prefill(layer: Any, md: Any, ns_tok: int, qkvz: torch.Tensor, ba: torch.Tensor, out: torch.Tensor) -> bool:

    lean = _lean()
    if lean is None:
        return False
    st = lean.step_prefill(layer, md, ns_tok, qkvz[ns_tok:])
    if st is None:
        return False
    if lean.q36_norm and not layer._q36_prepared:
        layer._q36_rt.prepare(layer)
    lean.run(layer, st, qkvz[ns_tok:], ba[ns_tok:], out[ns_tok:])
    return True

from vllm.q36.mixed_graphs import gdn as _mgg  # noqa: E402

def _mixed_graph(layer: Any) -> Any:
    g = _mgg.get()
    if g is None:
        g = _mgg.create(layer._q36_rt, _lean())
    return g

def maybe_attach(layer: Any, vllm_config: Any) -> None:

    layer._q36 = False
    if not grt.decode_enabled():
        return
    reason = grt.layer_supported(layer)
    from vllm.config import CompilationMode

    if reason is None and vllm_config.compilation_config.mode != CompilationMode.NONE:

        reason = (
            f"compilation mode {vllm_config.compilation_config.mode.name} (needs NONE: the eager model with "
            "breakable CUDA graphs, nightly's default for this model)"
        )
    if reason is not None:

        raise ValueError(f"VLLM_Q36_GDN_DECODE=1 but this GDN layer cannot use it: {reason}")
    device = layer.A_log.device if layer.A_log.device.type == "cuda" else torch.device("cuda")
    rt = grt.create_runtime(vllm_config, device)
    rt.register_layer(layer)
    layer._q36 = True
    layer._q36_rt = rt

    from vllm.q36 import flags_gdn030

    if flags_gdn030.GDN_DECODE_030.get() or rt.is_tp4:
        from vllm.q36.gdn030.install import maybe_install

        maybe_install(layer, rt)

def _metadata(layer: Any):
    raw = get_forward_context().attn_metadata
    return raw.get(layer.prefix) if isinstance(raw, dict) else None

def _decode_only_spec(md: Any) -> bool:
    return (
        md is not None
        and md.spec_sequence_masks is not None
        and md.num_spec_decodes > 0
        and md.num_prefills == 0
        and md.num_decodes == 0
        and getattr(md, "q36_slots", None) is not None
    )

def _family(rt: grt.Q36GdnRuntime, n: int) -> int:
    return gops.SMALL if (rt.use_small and n <= rt.small_max) else gops.PERSISTENT

def _per_batch_python() -> bool:

    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode

    mode = get_forward_context().cudagraph_runtime_mode
    if mode == CUDAGraphMode.FULL:
        return True
    return mode == CUDAGraphMode.NONE and BreakableCUDAGraphCapture.current() is None

def _prefetch_allowed() -> bool:

    return _per_batch_python()

def _prefetch(rt: grt.Q36GdnRuntime, owner: Any, target: Any, md_t: Any, n: int) -> None:

    if md_t is None or getattr(md_t, "q36_slots", None) is None or not _prefetch_allowed():
        return
    rt.prepare(target) if not target._q36_prepared else None
    if rt.is_tp4:
        from vllm.q36.gdn030 import ops as _o3

        pf_fn = _o3.prefetch_state
    else:
        pf_fn = gops.prefetch_state
    if rt.pf_late:
        from vllm.q36.moe_gemm import moe as _moe

        sd = _moe.side()
        with torch.cuda.stream(sd.fork()):
            pf_fn(
                target.kv_cache[1], target.kv_cache[0], target._q36_pend, target.in_proj_ba.weight,
                target._q36_params, md_t.q36_slots, md_t.q36_rslots, n,
            )
        sd.record_join()
        return
    cur = torch.cuda.current_stream()
    owner._q36_fork.record(cur)
    rt.side.wait_event(owner._q36_fork)
    with torch.cuda.stream(rt.side):
        pf_fn(
            target.kv_cache[1], target.kv_cache[0], target._q36_pend, target.in_proj_ba.weight, target._q36_params,
            md_t.q36_slots, md_t.q36_rslots, n,
        )
        owner._q36_prefetch_done.record(rt.side)
    rt.prefetch_pending = (owner, torch.cuda.is_current_stream_capturing())

def _join(rt: grt.Q36GdnRuntime) -> None:
    pend = rt.prefetch_pending
    if pend is None:
        return
    owner, captured = pend
    rt.prefetch_pending = None
    if captured == torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream().wait_event(owner._q36_prefetch_done)

def forward_cuda(layer: Any, hidden_states: torch.Tensor, qkvz_input: Any = None) -> torch.Tensor:
    rt: grt.Q36GdnRuntime = layer._q36_rt
    num_tokens = hidden_states.size(0)
    md = _metadata(layer)
    qkvz_in = hidden_states if qkvz_input is None else qkvz_input
    decode_only = _decode_only_spec(md)
    n = md.q36_slots.shape[0] if decode_only else 0
    fold = (
        decode_only
        and rt.use_fold
        and n <= rt.fold_max
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.stride(-1) == 1
        and _per_batch_python()
    )
    if (
        decode_only
        and rt.use_prefetch
        and layer._q36_index == 0
        and _family(rt, n) == gops.SMALL
    ):
        rt.prepare(layer)
        _prefetch(rt, layer, layer, md, n)
    if fold:
        mixed_qkvz, _ = layer.in_proj_qkvz(qkvz_in)
        ba = None
    elif layer._ba_stream is None:
        mixed_qkvz, _ = layer.in_proj_qkvz(qkvz_in)
        ba, _ = layer.in_proj_ba(hidden_states)
    else:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import _BA_PROJ_OVERLAP_MAX_TOKENS
        from vllm.utils.multi_stream_utils import execute_in_parallel

        start, done = layer._ba_events

        overlap = torch.cuda.is_current_stream_capturing() and (
            num_tokens <= _BA_PROJ_OVERLAP_MAX_TOKENS or rt.use_ba_overlap
        )
        if rt.use_ba_overlap:
            k = "ba_overlap" if overlap else "ba_serial"
            rt.glue_stats[k] += 1
            if overlap and num_tokens > _BA_PROJ_OVERLAP_MAX_TOKENS and not rt.glue_stats.get("ba_logged"):
                rt.glue_stats["ba_logged"] = 1
                _glue_log("q36 gdn-glue: in_proj_ba overlapped beside qkvz at %d rows (captured)", num_tokens)
        mixed_qkvz, (ba,) = execute_in_parallel(
            lambda: layer.in_proj_qkvz(qkvz_in)[0],
            [lambda: layer.in_proj_ba(hidden_states)[0]],
            start,
            [done],
            [layer._ba_stream],
            enable=overlap,
        )
    if (decode_only and rt.use_mxfp8_out
            and (_family(rt, n) == gops.SMALL or num_tokens > _MX_PERSISTENT_MIN_ROWS or rt.mx_lowb)
            and _per_batch_python() and _out_takes_mxfp8(layer)):

        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
        from vllm.q36.moe_gemm import ops as mops

        k_out = (layer.num_v_heads // layer.tp_size) * layer.head_v_dim

        if (rt.is_tp4 or _GDN_SMALL_R8C4) and _family(rt, n) == gops.SMALL:
            lay = mops.producer_layout(num_tokens, layer.out_proj)
        else:
            lay = mops.SF_R128C4
        xq, xsf = mops.empty_mxfp8(num_tokens, k_out, hidden_states.device, layout=lay)
        layer._q36_trigger = _mx_trigger(rt, layer, n, num_tokens)
        torch.ops.vllm.q36_gdn_core_mx(
            mixed_qkvz, ba, hidden_states if fold else None, xq, xsf, layer_name=_encode_layer_name(layer.prefix)
        )
        layer._q36_trigger = 1
        qa = QuantizedActivation(data=xq, scale=xsf, orig_dtype=hidden_states.dtype,
                                 orig_shape=torch.Size((num_tokens, k_out)), quant_key=kMxfp8Dynamic)
        output, _ = layer.out_proj(qa)
        _join(rt)
        return output
    core_attn_out = torch.empty(
        (num_tokens, layer.num_v_heads // layer.tp_size, layer.head_v_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    if ba is not None and _eager_mixed_mx(rt, layer, md):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
        from vllm.q36.moe_gemm import ops as mops

        k_out = (layer.num_v_heads // layer.tp_size) * layer.head_v_dim
        xq, xsf = mops.empty_mxfp8(num_tokens, k_out, hidden_states.device, r128=True)
        torch.ops.vllm.q36_gdn_core_mx(mixed_qkvz, ba, None, xq, xsf, layer_name=_encode_layer_name(layer.prefix))
        qa = QuantizedActivation(data=xq, scale=xsf, orig_dtype=hidden_states.dtype,
                                 orig_shape=torch.Size((num_tokens, k_out)), quant_key=kMxfp8Dynamic)
        output, _ = layer.out_proj(qa)
        _join(rt)
        return output

    if (rt.use_mixed_mx and _mgg.enabled() and _mgg.capturing() and _out_takes_mxfp8(layer)
            and (_mixed_graph(layer).q36 is None or _q36_graph_mx())):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
        from vllm.q36.moe_gemm import ops as mops

        k_out = core_attn_out.shape[1] * core_attn_out.shape[2]
        xq, xsf = mops.empty_mxfp8(num_tokens, k_out, hidden_states.device, r128=True)
        _mixed_graph(layer).capture_core(layer, mixed_qkvz, ba, core_attn_out, mx=(xq, xsf))
        rt.glue_stats["mixed_mx"] += 1
        if rt.glue_stats["mixed_mx"] == 1:
            _glue_log("q36 gdn-glue: graph-mode mixed GDN core with the MXFP8 epilogue captured (%d rows)", num_tokens)
        qa = QuantizedActivation(data=xq, scale=xsf, orig_dtype=hidden_states.dtype,
                                 orig_shape=torch.Size((num_tokens, k_out)), quant_key=kMxfp8Dynamic)
        output, _ = layer.out_proj(qa)
        _join(rt)
        return output

    mx = None
    layer._q36_mx = mx
    torch.ops.vllm.q36_gdn_core(
        mixed_qkvz, ba, hidden_states if fold else None, core_attn_out, layer_name=_encode_layer_name(layer.prefix)
    )
    layer._q36_mx = None
    if mx is not None:
        from vllm.q36.moe_gemm.moe import mxfp8_activation

        output, _ = layer.out_proj(mxfp8_activation(mx[0], mx[1], num_tokens, mx[0].shape[1]))
    else:
        output, _ = layer.out_proj(core_attn_out.flatten(-2))
    _join(rt)
    return output

_EAGER_MX: bool | None = None

def _eager_mixed_mx(rt: grt.Q36GdnRuntime, layer: Any, md: Any) -> bool:

    global _EAGER_MX
    if _EAGER_MX is None:
        from vllm.q36 import flags_gdn_prefill as FP

        _EAGER_MX = bool(FP.GDN_PREFILL_Q36_EAGER_MX.get()) and bool(FP.GDN_PREFILL_Q36.get())
    if not (_EAGER_MX and rt.use_mixed_mx):
        return False
    if (md is None or md.spec_sequence_masks is None or md.num_spec_decodes <= 0 or md.num_prefills <= 0
            or md.num_decodes != 0 or getattr(md, "q36_slots", None) is None):
        return False
    mask = md.spec_sequence_masks_cpu
    if mask is None or not bool(mask[: md.num_spec_decodes].all()):
        return False
    if torch.cuda.is_current_stream_capturing() or not _per_batch_python():
        return False
    return _lean() is not None and _out_takes_mxfp8(layer)

def _q36_graph_mx() -> bool:

    from vllm.q36.gdn_prefill import graph as _q36g

    return _q36g.takes_mxfp8()

def _glue_log(msg: str, *args: Any) -> None:
    from vllm.logger import init_logger

    init_logger(__name__).info(msg, *args)

from vllm.q36.moe_gemm.dense import SKINNY_MAX_M as _MX_PERSISTENT_MIN_ROWS  # noqa: E402

def _out_takes_mxfp8(layer: Any) -> bool:

    v = getattr(layer, "_q36_out_mx", None)
    if v is None:
        from vllm.q36.moe_gemm.moe import takes_mxfp8

        v = bool(takes_mxfp8(layer.out_proj))
        layer._q36_out_mx = v
    return v

def _mx_trigger(rt: grt.Q36GdnRuntime, layer: Any, n: int, rows: int) -> int:

    if rt.mx_late == 0 or _family(rt, n) != gops.PERSISTENT or rows > _MX_PERSISTENT_MIN_ROWS:
        return 1
    if rt.mx_late >= 2:
        return 2
    return 2 if _out_skinny(layer, rows) else 1

def _out_skinny(layer: Any, m: int) -> bool:

    cache = layer.__dict__.get("_q36_out_skinny")
    if cache is None:
        cache = {}
        layer.__dict__["_q36_out_skinny"] = cache
    v = cache.get(m)
    if v is None:
        v = cache[m] = _dense_is_skinny(layer.out_proj, m)
    return v

def _dense_is_skinny(lin: Any, m: int) -> bool:
    wrap = getattr(getattr(getattr(lin, "quant_method", None), "kernel", None), "_q36_dense", None)
    if wrap is None:
        return False
    from vllm.q36.moe_gemm import dense as D

    if m > D.SKINNY_MAX_M:
        return False
    t = D.policy().tactic(lin, m, wrap.max_ctas)
    if wrap.low is not None and D.LOW_MIN_M <= m <= D.SKINNY_MAX_M:
        n_pad, k = lin._q36_nk
        c = wrap.low.select(n_pad, k, wrap.max_ctas, m, t == D.STOCK)
        if c is not None:
            from vllm.q36.dense_gemm.lowb import Skinny

            return isinstance(c, Skinny)
    return t != D.STOCK

def _stock_nonspec(layer: Any, md: Any, qkvz: torch.Tensor, ba: torch.Tensor, out: torch.Tensor, ns_tok: int,
                   contiguous: bool) -> None:

    if contiguous and _lean_prefill(layer, md, ns_tok, qkvz, ba, out):
        return
    md2 = dataclasses.replace(
        md,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        spec_sequence_masks=None,
        spec_sequence_masks_cpu=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        spec_query_start_loc=None,
        num_accepted_tokens=None,
        uniform_spec_sequence_length=None,
        num_actual_tokens=md.num_actual_tokens - ns_tok,
        q36_slots=None,
        q36_rslots=None,
    )
    if contiguous:
        q_n, ba_n, o_n = qkvz[ns_tok:], ba[ns_tok:], out[ns_tok:]
    else:
        idx = md.non_spec_token_indx
        q_n, ba_n = qkvz.index_select(0, idx), ba.index_select(0, idx)
        o_n = torch.empty((idx.numel(),) + tuple(out.shape[1:]), dtype=out.dtype, device=out.device)
    fc = get_forward_context()
    saved = fc.attn_metadata[layer.prefix]
    fc.attn_metadata[layer.prefix] = md2
    try:
        layer._forward_core_fused_norm_packed(mixed_qkvz=q_n, ba=ba_n, core_attn_out=o_n)
    finally:
        fc.attn_metadata[layer.prefix] = saved
    if not contiguous:
        out.index_copy_(0, md.non_spec_token_indx, o_n)

def _core(layer: Any, qkvz: torch.Tensor, ba: torch.Tensor | None, xn: torch.Tensor | None,
          out: torch.Tensor | None, xq: torch.Tensor | None = None, xsf: torch.Tensor | None = None) -> None:
    rt: grt.Q36GdnRuntime = layer._q36_rt

    if _mgg.enabled():
        mg = _mixed_graph(layer)
        if _mgg.capturing():
            mg.capture_core(layer, qkvz, ba, out)
            return
        mg.warm_layer(layer)

    md = _metadata(layer)
    mx = getattr(layer, "_q36_mx", None)
    if xq is not None and not _decode_only_spec(md):

        _core_mixed_mx(layer, md, qkvz, ba, xq, xsf)
        return
    if xq is not None:

        if not _decode_only_spec(md):
            raise RuntimeError("q36 GDN MXFP8 out: not a decode-only spec batch")
    elif md is None or md.spec_sequence_masks is None or md.num_spec_decodes == 0 or md.q36_slots is None:

        if ba is None:
            ba, _ = layer.in_proj_ba(xn)

        if md is None:
            from vllm.q36.gdn_prefill import lean as _q36pf

            q36pf = _q36pf.get(qkvz.device)
            if q36pf is not None:
                q36pf.reserve(rt.max_reqs, rt.zero_positions.numel() - 64)

        if md is not None and md.spec_sequence_masks is None and md.num_prefills > 0:
            lean = _lean()
            if lean is not None:
                lean.warmup(layer)
                if _lean_prefill(layer, md, 0, qkvz, ba, out):
                    _quant_out(out, mx)
                    return

        layer._forward_core_fused_norm_packed(mixed_qkvz=qkvz, ba=ba, core_attn_out=out)
        _quant_out(out, mx)
        return
    rt.prepare(layer)
    out2 = out.view(out.shape[0], -1) if out is not None else None
    common = dict(
        params=layer._q36_params, ssm=layer.kv_cache[1], conv=layer.kv_cache[0], pend=layer._q36_pend,
        positions=rt.zero_positions, n_commit=rt.n_commit, ring_len=rt.ring_len, max_q=rt.max_q, pdl=rt.pdl,
    )
    if _decode_only_spec(md):
        slots, rslots = md.q36_slots, md.q36_rslots
        n = slots.shape[0]
        cu = md.spec_query_start_loc[: n + 1]
        family = _family(rt, n)
        fold = ba is None
        if xq is None:
            mx = {}
        else:
            from vllm.q36.moe_gemm import ops as mops

            ql = 1 if mops.sf_layout_of(xsf, xq.shape[0], xq.shape[1]) == mops.SF_R8C4 else 2
            mx = dict(xq=xq.view(torch.uint8), xsf=xsf, quant_layout=ql, q_m=xq.shape[0],
                      pdl_trigger=getattr(layer, "_q36_trigger", 1))
        gops.decode(
            qkvz=qkvz, ba=ba, xn=xn if fold else None, w_ba=layer.in_proj_ba.weight if fold else None,
            cu_seqlens=cu, slots=slots, rslots=rslots, out=out2, num_seqs=n, family=family, **common, **mx,
        )
        if layer._q36_last:
            if rt.advance_side and _prefetch_allowed():

                from vllm.q36.moe_gemm import moe as _moe

                sd = _moe.side()
                with torch.cuda.stream(sd.fork()):
                    gops.step_advance(cu, rslots, rt.n_commit, rt.ring_len, rt.decoded, n, rt.max_q,
                                      family == gops.SMALL)
                sd.record_join()
            else:
                gops.step_advance(cu, rslots, rt.n_commit, rt.ring_len, rt.decoded, n, rt.max_q, family == gops.SMALL)
        nxt = layer._q36_next
        if rt.use_prefetch and family == gops.SMALL and nxt is not None:
            _prefetch(rt, layer, nxt, _metadata(nxt), n)
        rt.stats["decode_calls"] += 1
        return

    if ba is None:
        ba, _ = layer.in_proj_ba(xn)
    lean = _lean()
    if lean is not None:
        lean.warmup(layer)
        if _mixed_lean(layer, rt, lean, md, qkvz, ba, out, out2, common):
            _quant_out(out2, mx)
            return
    ns = md.num_spec_decodes
    ns_tok = md.num_spec_decode_tokens
    mask = md.spec_sequence_masks_cpu
    leading = mask is not None and bool(mask[:ns].all())
    slots, rslots = md.q36_slots, md.q36_rslots
    cu = md.spec_query_start_loc[: ns + 1]
    if leading:
        q_s, ba_s, o_s = qkvz[:ns_tok], ba[:ns_tok], out2[:ns_tok]
    else:
        sidx = md.spec_token_indx
        q_s, ba_s = qkvz.index_select(0, sidx), ba.index_select(0, sidx)
        o_s = torch.empty((sidx.numel(), out2.shape[1]), dtype=out2.dtype, device=out2.device)
    fork = (
        rt.use_mixed_fork
        and md.num_prefills > 0
        and layer._q36_conv_done is not None
        and not torch.cuda.is_current_stream_capturing()
    )
    if fork:

        main = torch.cuda.current_stream()
        rt.pf_fork.record(main)
        rt.pf.wait_event(rt.pf_fork)
        with torch.cuda.stream(rt.pf):
            _stock_nonspec(layer, md, qkvz, ba, out, ns_tok, leading)
            rt.pf_join.record(rt.pf)
        main.wait_event(layer._q36_conv_done)
    gops.decode(qkvz=q_s, ba=ba_s, xn=None, w_ba=None, cu_seqlens=cu, slots=slots, rslots=rslots, out=o_s,
                num_seqs=ns, family=gops.PERSISTENT, **common)
    if not leading:
        out2.index_copy_(0, md.spec_token_indx, o_s)
    if layer._q36_last:
        gops.step_advance(cu, rslots, rt.n_commit, rt.ring_len, rt.decoded, ns, rt.max_q, False)
    if fork:
        torch.cuda.current_stream().wait_event(rt.pf_join)
    elif md.num_prefills > 0:
        _stock_nonspec(layer, md, qkvz, ba, out, ns_tok, leading)
    _quant_out(out2, mx)
    rt.stats["mixed_calls"] += 1

def _mixed_lean(layer: Any, rt: grt.Q36GdnRuntime, lean: Any, md: Any, qkvz: torch.Tensor, ba: torch.Tensor,
                out: torch.Tensor, out2: torch.Tensor, common: dict,
                mx: tuple[torch.Tensor, torch.Tensor] | None = None) -> bool:

    if torch.cuda.is_current_stream_capturing():
        return False
    mix = getattr(md, "_q36_mix", None)
    if mix is None:
        gops.ensure()
        ns = md.num_spec_decodes
        ns_tok = md.num_spec_decode_tokens
        mask = md.spec_sequence_masks_cpu
        leading = mask is not None and bool(mask[:ns].all())
        st = lean.step_prefill(layer, md, ns_tok, qkvz[ns_tok:]) if (leading and md.num_prefills > 0) else None
        mix = md._q36_mix = (ns, ns_tok, md.spec_query_start_loc[: ns + 1], st) if st is not None else False
    if mix is False:
        return False
    ns, ns_tok, cu, st = mix
    if mx is not None and getattr(st, "q36", None) is None:
        return False
    T_all = out2.shape[0]
    pf_mx = None if mx is None else (mx[0], mx[1], T_all, ns_tok)
    if lean.q36_norm and not layer._q36_prepared:
        rt.prepare(layer)
    fork = rt.use_mixed_fork and layer._q36_conv_done is not None
    main = torch.cuda.current_stream()
    if fork:
        rt.pf_fork.record(main)
        rt.pf.wait_event(rt.pf_fork)
        torch.cuda.set_stream(rt.pf)
        try:
            lean.run(layer, st, qkvz[ns_tok:], ba[ns_tok:], out[ns_tok:], rt.pf, mx=pf_mx)
            rt.pf_join.record(rt.pf)
        finally:
            torch.cuda.set_stream(main)
        main.wait_event(layer._q36_conv_done)
    slots, rslots = md.q36_slots, md.q36_rslots
    if mx is None:
        dec_out, xq, xsf, ql, q_m = out2[:ns_tok], None, None, 0, 0
    else:
        dec_out, xq, xsf, ql, q_m = None, mx[0].view(torch.uint8), mx[1], 2, (T_all + 127) // 128 * 128
    torch.ops.q36_ops.gdn_decode(
        qkvz[:ns_tok], ba[:ns_tok], None, None, common["params"], common["ssm"], common["conv"], common["pend"], cu,
        common["positions"], slots, rslots, common["n_commit"], common["ring_len"], dec_out, xq, xsf, ql, q_m,
        None, None, None, None, ns, common["max_q"], gops.PERSISTENT, common["pdl"],
    )
    if layer._q36_last:
        gops.step_advance(cu, rslots, rt.n_commit, rt.ring_len, rt.decoded, ns, rt.max_q, False)
    if fork:
        main.wait_event(rt.pf_join)
    else:
        lean.run(layer, st, qkvz[ns_tok:], ba[ns_tok:], out[ns_tok:], main, mx=pf_mx)
    rt.stats["mixed_calls"] += 1
    if mx is not None:
        c = rt.glue_stats["eager_mx"] = rt.glue_stats.get("eager_mx", 0) + 1
        if c in (1, 30, 300, 3000, 30000, 300000):
            _glue_log("q36 gdn-prefill-enable: eager mixed GDN core with the MXFP8 epilogue: %d layer calls "
                      "(this one %d rows; bf16 + act_quant fallbacks %d)", c, T_all,
                      rt.glue_stats.get("eager_mx_quant", 0))
    return True

def _core_mixed_mx(layer: Any, md: Any, qkvz: torch.Tensor, ba: torch.Tensor, xq: torch.Tensor,
                   xsf: torch.Tensor) -> None:

    rt: grt.Q36GdnRuntime = layer._q36_rt
    T = qkvz.shape[0]
    out = torch.empty((T, layer.num_v_heads // layer.tp_size, layer.head_v_dim), dtype=qkvz.dtype,
                      device=qkvz.device)
    out2 = out.view(T, -1)
    lean = _lean()
    if lean is not None:
        lean.warmup(layer)
        rt.prepare(layer)
        common = dict(
            params=layer._q36_params, ssm=layer.kv_cache[1], conv=layer.kv_cache[0], pend=layer._q36_pend,
            positions=rt.zero_positions, n_commit=rt.n_commit, ring_len=rt.ring_len, max_q=rt.max_q, pdl=rt.pdl,
        )
        if _mixed_lean(layer, rt, lean, md, qkvz, ba, out, out2, common, mx=(xq, xsf)):
            return
    from vllm.q36.moe_gemm import ops as mops

    _core(layer, qkvz, ba, None, out)
    mops.act_quant(out2, out2.shape[1], out=(xq, xsf), pdl=True)
    c = rt.glue_stats["eager_mx_quant"] = rt.glue_stats.get("eager_mx_quant", 0) + 1
    if c in (1, 30, 300, 3000, 30000):
        _glue_log("q36 gdn-prefill-enable: eager mixed GDN core not on q36's lean chain, bf16 + act_quant (%d layer "
                  "calls, %d rows)", c, T)

def _quant_out(out: torch.Tensor, mx) -> None:

    if mx is None:
        return
    from vllm.q36.moe_gemm import ops as mops

    o = out.reshape(out.shape[0], -1)
    mops.act_quant(o[: mx[2]], o.shape[1], out=(mx[0], mx[1]), pdl=True)

def _gdn_core_impl(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor | None,
    xn: torch.Tensor | None,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    _core(layer, mixed_qkvz, ba, xn, core_attn_out)

_gdn_core_break = eager_break_during_capture(_gdn_core_impl)

def q36_gdn_core(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor | None,
    xn: torch.Tensor | None,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:

    if _mgg.enabled() and _mgg.capturing():
        return _gdn_core_impl(mixed_qkvz, ba, xn, core_attn_out, layer_name)
    return _gdn_core_break(mixed_qkvz, ba, xn, core_attn_out, layer_name)

direct_register_custom_op(
    op_name="q36_gdn_core",
    op_func=q36_gdn_core,
    mutates_args=["core_attn_out"],
)

@eager_break_during_capture
def q36_gdn_core_mx(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor | None,
    xn: torch.Tensor | None,
    xq: torch.Tensor,
    xsf: torch.Tensor,
    layer_name: LayerNameType,
) -> None:

    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    _core(layer, mixed_qkvz, ba, xn, None, xq, xsf)

direct_register_custom_op(
    op_name="q36_gdn_core_mx",
    op_func=q36_gdn_core_mx,
    mutates_args=["xq", "xsf"],
)
