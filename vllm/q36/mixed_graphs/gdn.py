# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.q36 import flags_mixed_graphs as FG
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

CK_N = 128
CP_MIN_TOKENS = 8192
_RING = 4
_ALIGN = 32

_GRAPH: GraphGdn | None = None
_ON = bool(FG.MIXED_GRAPH_GDN)
if FG.MIXED_GRAPH_FALLBACK.get() not in ("graph", "eager"):
    raise ValueError(f"VLLM_Q36_MIXED_GRAPH_FALLBACK={FG.MIXED_GRAPH_FALLBACK.get()!r}: use graph or eager")
_DUAL = _ON and FG.MIXED_GRAPH_FALLBACK.get() == "graph"

_VARIANT = True

FORCE_PREFIX = False

FORM_V1 = "fi1"
_PENDING_FORM: int | None = None

def enabled() -> bool:
    return _ON

def dual() -> bool:

    return _DUAL

def get() -> GraphGdn | None:
    return _GRAPH

def set_variant(graph_mode: bool | str) -> None:
    global _VARIANT, _PENDING_FORM

    if graph_mode is True and _PENDING_FORM == 1:
        graph_mode = FORM_V1
    _PENDING_FORM = None
    _VARIANT = graph_mode

FORM_V1_MIN_BUCKET = 512

def extra_variants(num_tokens: int | None = None) -> list[str]:

    if not _DUAL:
        return []
    from vllm.q36.gdn_prefill import graph as _q36g

    if not (_q36g.enabled() and _q36g.form_rule()):
        return []
    return [FORM_V1] if num_tokens is None or num_tokens >= FORM_V1_MIN_BUCKET else []

def _stage_form(mg: Any) -> None:

    global _PENDING_FORM
    q = mg.q36
    _PENDING_FORM = q.step_form if (q is not None and q.rule) else None

def variant() -> bool:
    return _VARIANT

def key_fn(*args: Any, **kwargs: Any) -> bool:

    return _VARIANT

def capturing() -> bool:

    if not _VARIANT:
        return False
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    cap = BreakableCUDAGraphCapture.current()
    return cap is not None and cap._capturing

def create(rt: Any, lean: Any, vllm_config: Any | None = None) -> GraphGdn:
    global _GRAPH
    if _GRAPH is None:
        if lean is None or not lean.slot or not lean.q36_norm:
            raise ValueError(
                "VLLM_Q36_MIXED_GRAPH_GDN needs VLLM_Q36_GDN_MIXED_LEAN, VLLM_Q36_GDN_MIXED_SLOT and "
                "VLLM_Q36_GDN_MIXED_Q36NORM (slot addressing and q36's gated norm read device-side row ranges)"
            )
        if not rt.use_mixed_fork:
            raise ValueError(
                "VLLM_Q36_MIXED_GRAPH_GDN records the eager lean path's stream layout: it needs VLLM_Q36_GDN_MIXED_FORK"
            )
        _GRAPH = GraphGdn(rt, lean, vllm_config)
    return _GRAPH

def _q36g_mx() -> bool:
    from vllm.q36.gdn_prefill import graph as _q36g

    return _q36g.takes_mxfp8()

def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN

DEC_UNIT_US = 6.3

def decode_cap(ns: int, lens: Any, vs: int, sms: int) -> int:

    from vllm.q36.gdn_prefill import select as S

    units = 16 * ns
    n = len(lens)
    free = sms - min(n * S.NUM_V_HEADS * vs, sms)
    if units <= 0 or n <= 0 or free <= 0:
        return 0
    if units <= free:
        return free
    t_fi = S.fi_makespan_lens(vs, lens, sms)
    t_all = -(-units // sms) * DEC_UNIT_US
    t_cap = -(-units // free) * DEC_UNIT_US
    return int(free) if max(t_fi, t_cap) < t_all + t_fi else 0

_G_MAX = 4

class _Group:

    def __init__(self, k: int, mp: int, cap: int, md: int, device: torch.device, ck_rowblk: torch.Tensor,
                 ck_blocks: torch.Tensor):
        z = lambda n: torch.zeros(n, dtype=torch.int32, device=device)  # noqa: E731
        self.k = k
        self.cidx, self.read_idx, self.out_idx = z(mp), z(mp), z(mp)
        self.ck_rowblk = ck_rowblk
        self.ck_blocks = ck_blocks
        self.slots = z(md)
        self.read_idx.fill_(-1)
        self.out_idx.fill_(-1)
        self.ck_blocks.fill_(-1)

class GraphGdn:
    def __init__(self, rt: Any, lean: Any, vllm_config: Any | None):
        from vllm.q36.mixed_graphs.ops import ensure_ops

        ensure_ops()
        if vllm_config is None:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        self.rt = rt
        self.lean = lean
        dev = rt.device
        self.device = dev
        self.md = int(rt.max_reqs)
        self.mp = FG.MIXED_GRAPH_MAX_PREFILLS.get() or 64
        cc = vllm_config.compilation_config
        sizes = list(cc.prefill_cudagraph_capture_token_sizes or []) + list(cc.cudagraph_capture_sizes or [])
        self.max_tokens = max(sizes + [int(cc.max_cudagraph_capture_size or 0), 1])

        self.sizes = sorted(set(int(x) for x in (cc.prefill_cudagraph_capture_token_sizes or sizes)))
        self.cap = self.max_tokens // CK_N + 8

        o: dict[str, Any] = {}
        o["ns"], o["row_lo"] = 0, 1
        o["qsl"] = _ALIGN
        o["ck_off"] = _al(o["qsl"] + self.mp + 1)
        o["ck_map"] = _al(o["ck_off"] + self.mp)
        o["cu_dec"] = _al(o["ck_map"] + self.cap)
        o["rslots"] = _al(o["cu_dec"] + self.md + 1)
        o["hinit"] = _al(o["rslots"] + self.md)
        nxt = _al(o["hinit"] + self.mp)
        o["ckrow"], o["ckblk"] = [], []
        for _ in range(_G_MAX):
            o["ckrow"].append(nxt)
            o["ckblk"].append(_al(nxt + self.mp))
            nxt = _al(o["ckblk"][-1] + self.cap)

        o["q36pos0"] = nxt
        o["q36live"] = _al(nxt + self.mp)
        nxt = _al(o["q36live"] + 2)
        o["dcap"] = nxt
        nxt = _al(nxt + 1)
        n32 = nxt
        self.off = o

        self.one_upload = bool(FG.MIXED_UPLOAD.get())
        self._o_ck = _al(n32 * 4)
        self._nbytes = self._o_ck + (self.mp + 1) * 8
        self._buf: torch.Tensor | None = None
        if self.one_upload:
            self._buf = torch.zeros(self._nbytes, dtype=torch.uint8, device=dev)
            self.i32 = self._buf[: n32 * 4].view(torch.int32)
        else:
            self.i32 = torch.zeros(n32, dtype=torch.int32, device=dev)

        v = lambda a, n: self.i32[a : a + n]  # noqa: E731
        self.ns = v(0, 1)
        self.row_lo = v(1, 1)
        self.qsl = v(o["qsl"], self.mp + 1)
        self.ck_off = v(o["ck_off"], self.mp)
        self.ck_map = v(o["ck_map"], self.cap)
        self.cu_dec = v(o["cu_dec"], self.md + 1)
        self.rslots = v(o["rslots"], self.md)
        self.hinit = v(o["hinit"], self.mp)
        self.q36pos0 = v(o["q36pos0"], self.mp)
        self.q36live = v(o["q36live"], 2)
        self.dcap = v(o["dcap"], 1)
        self.ck_map.fill_(-1)
        self.rslots.fill_(rt.dummy_rslot)
        if self._buf is not None:
            self.cu_ck = self._buf[self._o_ck : self._nbytes].view(torch.int64)
        else:
            self.cu_ck = torch.zeros(self.mp + 1, dtype=torch.int64, device=dev)
        self.has_init = torch.zeros(self.mp, dtype=torch.bool, device=dev)
        self.lean_md: Any = None
        self._plan: tuple | None = None
        self.verify = bool(FG.MIXED_GRAPH_VERIFY.get())
        self.lean_meta = bool(FG.MIXED_GRAPH_LEAN_META.get())
        if self.one_upload:
            self.host_buf = [torch.zeros(self._nbytes, dtype=torch.uint8, pin_memory=True) for _ in range(_RING)]
            self.host = [(b[: n32 * 4].view(torch.int32), b[self._o_ck : self._nbytes].view(torch.int64))
                         for b in self.host_buf]
            self.copy_stream = torch.cuda.Stream(device=dev)
        else:
            self.host = [
                (torch.zeros(n32, dtype=torch.int32, pin_memory=True), torch.zeros(self.mp + 1, dtype=torch.int64,
                                                                                   pin_memory=True))
                for _ in range(_RING)
            ]
        self.host_np = [(a.numpy(), b.numpy()) for a, b in self.host]
        self._early: tuple[int, Any] | None = None
        self.events: list[torch.Event | None] = [None] * _RING
        self.slot = 0
        self.groups: dict[int, _Group] = {}
        self.group_prefix: dict[int, str] = {}
        self.compiled: dict[int, Any] = {}
        self.warmed: set[int] = set()
        self.work: tuple[torch.Tensor, ...] | None = None
        self.fi_ws: torch.Tensor | None = None
        self._cu_streams: dict[int, Any] = {}
        self.stats: dict[str, Any] = {"staged": 0, "lean": 0, "noop": 0, "captured_cores": 0, "eager": {},
                                      "verify_mismatch": 0}
        self._t_log = time.monotonic()
        self._log_every = FG.MIXED_GRAPH_STATS_S.get() or 60

        from vllm.q36.gdn_prefill import graph as _q36g

        self.q36 = _q36g.Q36Graph(self) if _q36g.enabled() else None
        self.q36_np = _q36g.NP if self.q36 is not None else self.mp

        from vllm.q36 import flags_w3_mixed_gpu as FW

        self.dec_cap = bool(FW.MIXED_GDN_DEC_CAP.get()) and self.q36 is not None
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.stats["dcap"] = 0
        logger.info(
            "q36 mixed graphs: GDN cores captured in the breakable graphs of mixed steps (<= %d tokens, <= %d "
            "prefill rows, <= %d decode rows, checkpoints every %d tokens)",
            self.max_tokens, self.mp, self.md, CK_N,
        )

    def warm_layer(self, layer: Any) -> None:

        key = id(layer)
        if key in self.warmed or torch.cuda.is_current_stream_capturing():
            return
        rt = self.rt
        gid = rt._group_of.get(layer.prefix)
        ssm = layer.kv_cache[1] if isinstance(getattr(layer, "kv_cache", None), (list, tuple)) else None
        if gid is None or ssm is None or ssm.dim() != 4:
            return
        rt.prepare(layer)
        if gid not in self.groups:
            k = len(self.groups)
            if k >= _G_MAX:
                raise RuntimeError(f"q36 mixed graphs: more than {_G_MAX} GDN KV-cache groups")
            o = self.off
            self.groups[gid] = _Group(
                k, self.mp, self.cap, self.md, self.device, self.i32[o["ckrow"][k] : o["ckrow"][k] + self.mp],
                self.i32[o["ckblk"][k] : o["ckblk"][k] + self.cap],
            )
            self.group_prefix[gid] = layer.prefix
        nk = layer.num_k_heads // layer.tp_size
        nv = layer.num_v_heads // layer.tp_size
        D = layer.head_k_dim
        if self.work is None:
            T = self.max_tokens
            bf = torch.bfloat16
            self.work = (
                torch.empty(T, nk, D, dtype=bf, device=self.device),
                torch.empty(T, nk, D, dtype=bf, device=self.device),
                torch.empty(T, nv, layer.head_v_dim, dtype=bf, device=self.device),
                torch.empty(T, nv, dtype=torch.float32, device=self.device),
                torch.empty(T, nv, dtype=torch.float32, device=self.device),
            )
            self.fi_ws = torch.empty(self.lean._ws_bytes, dtype=torch.int8, device=self.device)
        self.compiled[key] = self._compile(layer, ssm, nk, nv, D)
        if self.q36 is not None:
            self.q36.warm(self.max_tokens)
        self.warmed.add(key)

    def _compile(self, layer: Any, ssm: torch.Tensor, nk: int, nv: int, D: int) -> Any:

        from vllm.q36.mixed_step import gdn_prefill as gp

        T, dev = CK_N, ssm.device
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.nn.functional.normalize(torch.randn(T, nk, D, device=dev, generator=g), dim=-1).to(torch.bfloat16)
        k = torch.nn.functional.normalize(torch.randn(T, nk, D, device=dev, generator=g), dim=-1).to(torch.bfloat16)
        v = torch.randn(T, nv, layer.head_v_dim, device=dev, generator=g).to(torch.bfloat16)
        gate = torch.full((T, nv), 0.99, dtype=torch.float32, device=dev)
        beta = torch.full((T, nv), 0.5, dtype=torch.float32, device=dev)
        out = torch.empty(T, nv, layer.head_v_dim, dtype=torch.bfloat16, device=dev)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
        none = torch.full((1,), -1, dtype=torch.int32, device=dev)
        gp._SEEN[0] = None
        self.lean.kernel(
            q, k, v, gate, beta, out, qsl, ssm, ssm, 1.0 / math.sqrt(D),
            checkpoint_every_n_tokens=CK_N, cu_checkpoints=torch.tensor([0, 1], dtype=torch.int64, device=dev),
            output_checkpoints=ssm, state_indices=none, output_state_indices=none,
            checkpoint_state_indices=torch.full((1,), -1, dtype=torch.int32, device=dev),
        )
        seen = gp._SEEN[0]
        if seen is None or "compiled" not in seen:
            raise RuntimeError("q36 mixed graphs: FlashInfer's compiled GDN chunk kernel was not recorded")
        torch.accelerator.synchronize()
        return seen["compiled"]

    def _cu_stream(self, stream: torch.cuda.Stream) -> Any:
        h = stream.cuda_stream
        cs = self._cu_streams.get(h)
        if cs is None:
            import cuda.bindings.driver as cuda

            cs = self._cu_streams[h] = cuda.CUstream(h)
        return cs

    def capture_core(self, layer: Any, qkvz: torch.Tensor, ba: torch.Tensor, out: torch.Tensor,
                     mx: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:

        from vllm.q36.gdn import ops as gops
        from vllm.q36.mixed_step.gdn_prefill import _conv_state
        from vllm.q36.mixed_step.ops import export_conv

        fn = self.compiled.get(id(layer))
        if fn is None or self.work is None or ba is None:
            raise RuntimeError(f"q36 mixed graphs: {layer.prefix} was not warmed up before the graph capture")
        rt = self.rt
        gb = self.groups[rt._group_of[layer.prefix]]
        T = qkvz.shape[0]
        if T > self.max_tokens:
            raise RuntimeError(f"q36 mixed graphs: {T} tokens > {self.max_tokens}")
        nk = layer.num_k_heads // layer.tp_size
        nv = layer.num_v_heads // layer.tp_size
        qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
        qkv = qkvz[:, :qkv_size]
        z = qkvz[:, qkv_size:]
        b = ba[:, :nv]
        a = ba[:, nv:]
        w = layer.conv1d.weight
        conv_state = _conv_state(layer)
        ssm = layer.kv_cache[1]
        out2 = out.view(T, -1)
        q, k, v, g, beta = (t[:T] for t in self.work)
        main = torch.cuda.current_stream()
        rt.pf_fork.record(main)
        rt.pf.wait_event(rt.pf_fork)
        torch.cuda.set_stream(rt.pf)
        try:
            if self.q36 is not None:
                if mx is not None and not _q36g_mx():
                    raise RuntimeError("q36 mixed graphs: the q36 prefill chain writes bf16 only "
                                       "(VLLM_Q36_GDN_PREFILL_Q36_MX off)")
                self.q36.capture(self, layer, gb, qkvz, ba, out2, mx)
            else:
                torch.ops._C.gdn_prefill_conv(
                    qkv, w.view(w.size(0), w.size(2)), conv_state, self.qsl, gb.cidx, self.has_init, a, b,
                    layer.A_log, layer.dt_bias, q, k, v, g, beta, nk, layer.head_k_dim, True, layer.beta_scale,
                    NULL_BLOCK_ID,
                )
                layer._q36_conv_done.record(rt.pf)
                fn(
                    q, k, v, g, beta, out, self.qsl, ssm, ssm, gb.read_idx, ssm, self.cu_ck, gb.out_idx,
                    gb.ck_blocks, None, CK_N, 1.0 / math.sqrt(layer.head_k_dim), self.fi_ws, self._cu_stream(rt.pf),
                )
                export_conv(conv_state, qkv, self.qsl, self.ck_off, gb.ck_rowblk, NULL_BLOCK_ID,
                            layer.conv_kernel_size - 1)
                if mx is None:
                    torch.ops.q36_ops.gdn_gated_norm(out2, out2, z, layer._q36_params, self.row_lo)
                else:
                    torch.ops.q36_ops.gdn_gated_norm_mx(mx[0].view(torch.uint8), mx[1], out2, z, layer._q36_params,
                                                        self.row_lo, T)
            rt.pf_join.record(rt.pf)
        finally:
            torch.cuda.set_stream(main)
        main.wait_event(layer._q36_conv_done)
        if mx is None:
            dec_out, xq, xsf, ql, q_m = out2, None, None, 0, 0
        else:
            dec_out, xq, xsf, ql, q_m = None, mx[0].view(torch.uint8), mx[1], 2, (T + 127) // 128 * 128
        torch.ops.q36_ops.gdn_decode(
            qkvz, ba, None, None, layer._q36_params, ssm, layer.kv_cache[0], layer._q36_pend, self.cu_dec,
            rt.zero_positions, gb.slots, self.rslots, rt.n_commit, rt.ring_len, dec_out, xq, xsf, ql, q_m, None, None,
            None, None, self.md, rt.max_q, gops.PERSISTENT, rt.pdl, self.ns,
            **({"grid_dev": self.dcap} if self.dec_cap else {}),
        )
        if layer._q36_last:
            torch.ops.q36_ops.gdn_step_advance(
                self.cu_dec, self.rslots, rt.n_commit, rt.ring_len, rt.decoded, self.md, rt.max_q, False, self.ns
            )
        main.wait_event(rt.pf_join)
        self.stats["captured_cores"] += 1

    def _fail(self, reason: str) -> bool:
        d = self.stats["eager"]
        d[reason] = d.get(reason, 0) + 1
        self._maybe_log()
        return False

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._t_log >= self._log_every:
            self._t_log = now
            logger.info("q36 mixed graphs: %s%s", self.stats,
                        f" q36 prefill forms {self.q36.stats}" if self.q36 is not None else "")

    def _host_slot(self) -> int:
        i = self.slot
        ev = self.events[i]
        if ev is not None:
            ev.synchronize()
        self.slot = (i + 1) % _RING
        return i

    def _upload(self, i: int) -> None:

        early = self._early
        self._early = None
        if early is not None and early[0] == i:
            torch.cuda.current_stream().wait_event(early[1])
            return
        if self._buf is not None:
            self._buf.copy_(self.host_buf[i], non_blocking=True)
            ev = self.events[i]
            if ev is None:
                ev = self.events[i] = torch.Event()
            ev.record()
            return

        h32, h64 = self.host[i]
        self.i32.copy_(h32, non_blocking=True)
        self.cu_ck.copy_(h64, non_blocking=True)
        ev = self.events[i]
        if ev is None:
            ev = self.events[i] = torch.Event()
        ev.record()

    def _upload_early(self, i: int) -> None:

        assert self._buf is not None
        main = torch.cuda.current_stream()
        ready = torch.cuda.Event()
        ready.record(main)
        cs = self.copy_stream
        with torch.cuda.stream(cs):
            cs.wait_event(ready)
            self._buf.copy_(self.host_buf[i], non_blocking=True)
            ev = self.events[i]
            if ev is None or not isinstance(ev, torch.cuda.Event):
                ev = self.events[i] = torch.cuda.Event()
            ev.record(cs)
        self._early = (i, ev)

    def bucket(self, tokens: int) -> int:

        import bisect

        i = bisect.bisect_left(self.sizes, tokens)
        return self.sizes[i] if i < len(self.sizes) else 0

    def _form_bucket(self, a32: Any, tokens: int) -> None:

        q = self.q36
        if q is None or not q.rule or q.step_form != 1 or self.bucket(tokens) >= FORM_V1_MIN_BUCKET:
            return
        q.step_form = 2
        lv = self.off["q36live"]
        a32[lv + 1] = a32[lv]
        a32[lv] = 0
        q.stats["fi1"] -= 1
        q.stats["fi2"] += 1

    def _write_dcap(self, a32: Any, ns: int, nseq: int, pos0: Any | None) -> None:

        c = self.off["dcap"]
        a32[c] = 0
        if not self.dec_cap or ns <= 0 or nseq <= 0:
            return
        q0 = self.off["qsl"]
        lens = a32[q0 + 1 : q0 + nseq + 1] - a32[q0 : q0 + nseq]
        lens = lens + ((pos0[:nseq] % 128) if pos0 is not None else 64)
        vs = self.q36.step_form or 2
        cap = decode_cap(ns, lens, vs, self.sms)
        a32[c] = cap
        if cap:
            self.stats["dcap"] += 1

    def stage_noop(self) -> None:

        if not self.groups:
            return
        i = self._host_slot()
        a32, a64 = self.host_np[i]
        a32[:] = 0
        a32[self.off["ck_map"] : self.off["ck_map"] + self.cap] = -1
        a64[:] = 0
        self._upload(i)
        for gb in self.groups.values():
            torch.ops.q36_ops.mixed_graph_stage_gdn(
                gb.cidx, gb.read_idx, gb.out_idx, gb.ck_rowblk, gb.ck_blocks, gb.slots, None, None, None, None,
                None, self.ck_map, None, None, 0, 0, NULL_BLOCK_ID,
            )
        self.stats["noop"] += 1

    def plan(self, input_batch: Any, model_state: Any) -> bool:

        self.lean_md = None
        self._plan = None
        if not self.lean_meta or not self.groups or FORCE_PREFIX:
            return False
        ctx = getattr(model_state, "_mamba_ctx", None)
        if ctx is None or getattr(model_state, "num_speculative_tokens", 0) <= 0:
            return False
        if len(self.groups) != len(set(self.rt._group_of.values())):
            return False
        gpos = {g: i for i, g in enumerate(ctx.mamba_group_ids)}
        if any(g not in gpos for g in self.groups):
            return False
        n_req = int(input_batch.num_reqs)
        nst = input_batch.num_scheduled_tokens[:n_req]
        isp = input_batch.is_prefilling_np[:n_req]
        if input_batch.prefill_runs_as_decode_np is not None:
            isp = isp & ~input_batch.prefill_runs_as_decode_np[:n_req]
        nspec = int(model_state.num_speculative_tokens)
        is_dec = ~isp & (nst > 0) & (nst <= nspec + 1)
        ns = int(is_dec.sum())
        nseq = n_req - ns
        if ns and not bool(is_dec[:ns].all()):
            return False
        if nseq == 0 or nseq > self.q36_np or ns > self.md or not bool((nst[ns:] > 0).all()):
            return False
        if ns == 0 and bool((nst == 1).any()):
            return False
        qsl_np = input_batch.query_start_loc_np
        ns_tok = int(qsl_np[ns])
        tp = int(qsl_np[n_req]) - ns_tok
        if tp >= CP_MIN_TOKENS:
            return False
        ckpts = input_batch.mamba_prefill_checkpoints or {}
        offs = None
        rows_ck: dict[int, dict[int, tuple[int, int]]] = {}
        for gid in self.groups:
            g = ckpts.get(gid)
            sel = {r: v for r, v in g.items() if ns <= r < n_req} if g else {}
            rows_ck[gid] = sel
            o_g = tuple(sel[r][0] if r in sel else 0 for r in range(ns, n_req))
            if offs is None:
                offs = o_g
            elif o_g != offs:
                return False
        if offs is not None and any(x % CK_N for x in offs):
            return False
        i = self._host_slot()
        a32, a64 = self.host_np[i]
        o = self.off
        a32[0] = ns
        a32[1] = ns_tok
        q0 = o["qsl"]
        a32[q0 : q0 + nseq + 1] = qsl_np[ns : n_req + 1]
        a32[q0 + nseq + 1 : q0 + self.mp + 1] = qsl_np[n_req]
        c0, m0 = o["ck_off"], o["ck_map"]
        a32[c0 : c0 + self.mp] = 0
        a32[m0 : m0 + self.cap] = -1
        qlens = np.diff(qsl_np[ns : n_req + 1])
        a64[0] = 0
        if nseq:
            np.cumsum(qlens // CK_N, out=a64[1 : nseq + 1])
        a64[nseq + 1 :] = a64[nseq]
        has_ck = offs is not None and any(offs)
        if has_ck:
            a32[c0 : c0 + nseq] = offs
        d0 = o["cu_dec"]
        a32[d0 : d0 + ns + 1] = qsl_np[: ns + 1]
        r0 = o["rslots"]
        a32[r0 : r0 + ns] = input_batch.idx_mapping_np[:ns]
        h0 = o["hinit"]
        a32[h0 : h0 + nseq] = input_batch.num_computed_tokens_np[ns:n_req] > 0
        if self.q36 is not None:
            self.q36.write_host(a32, o, nseq, tp, ns_tok, input_batch.num_computed_tokens_np[ns:n_req])
        self._form_bucket(a32, int(qsl_np[n_req]))
        self._write_dcap(a32, ns, nseq, input_batch.num_computed_tokens_np[ns:n_req])
        for gid, gb in self.groups.items():
            k0, b0 = o["ckrow"][gb.k], o["ckblk"][gb.k]
            a32[k0 : k0 + self.mp] = 0
            a32[b0 : b0 + self.cap] = -1
            if has_ck:
                for r, (off, blk) in rows_ck[gid].items():
                    if off:
                        j = r - ns
                        a32[k0 + j] = blk
                        a32[b0 + int(a64[j]) + off // CK_N - 1] = blk
                        a32[m0 + int(a64[j]) + off // CK_N - 1] = j
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        self.lean_md = GDNAttentionMetadata(
            num_prefills=nseq, num_prefill_tokens=tp, num_decodes=0, num_decode_tokens=0, num_spec_decodes=ns,
            num_spec_decode_tokens=ns_tok, num_actual_tokens=int(qsl_np[n_req]),
        )
        self._plan = (i, ns, nseq, gpos, ctx)
        if self.one_upload and not self.verify:
            self._upload_early(i)
        if self.verify:
            self.lean_md = None
        return True

    def stage_lean(self, attn_metadata: Any = None, input_batch: Any = None) -> None:

        assert self._plan is not None
        i, ns, nseq, gpos, ctx = self._plan
        self._plan = None
        self.lean_md = None
        self._upload(i)
        al = ctx.aligned_state_indices
        first = True
        for gid, gb in self.groups.items():
            torch.ops.q36_ops.mixed_graph_stage_gdn_lean(
                gb.cidx, gb.read_idx, gb.out_idx, gb.slots, self.has_init if first else None, al[gpos[gid]],
                self.hinit, nseq, ns, NULL_BLOCK_ID,
            )
            first = False
        if self.q36 is not None:
            self.q36.stage(self, nseq)
            _stage_form(self)
        self.stats["lean"] += 1
        if self.verify and attn_metadata is not None:
            self._verify(attn_metadata, input_batch)
        self._maybe_log()

    def _snapshot(self) -> list[torch.Tensor]:
        out = [self.i32.clone(), self.cu_ck.clone(), self.has_init.clone()]
        for gb in self.groups.values():
            out += [gb.cidx.clone(), gb.read_idx.clone(), gb.out_idx.clone(), gb.slots.clone()]
        return out

    def _verify(self, attn_metadata: Any, input_batch: Any) -> None:

        lean = self._snapshot()
        if not self.stage(attn_metadata, input_batch, count=False):
            self.stats["verify_mismatch"] += 1
            logger.warning("q36 mixed graphs verify: the metadata path refused a step the lean path took")
            return
        ref = self._snapshot()
        torch.accelerator.synchronize()
        o = self.off
        ns = int(ref[0][0])
        names = ["i32", "cu_ck", "has_init"] + [f"g{gb.k}.{n}" for gb in self.groups.values()
                                                for n in ("cidx", "read_idx", "out_idx", "slots")]
        bad = []
        for name, a, b in zip(names, lean, ref):
            if name == "i32":

                secs = [(0, 2), (o["qsl"], self.mp + 1), (o["ck_off"], self.mp), (o["cu_dec"], ns + 1),
                        (o["rslots"], ns)]
                secs += [(o["ckrow"][gb.k], self.mp) for gb in self.groups.values()]
                secs += [(o["ckblk"][gb.k], self.cap) for gb in self.groups.values()]
                for s0, n in secs:
                    if not torch.equal(a[s0 : s0 + n], b[s0 : s0 + n]):
                        bad.append(f"i32[{s0}:{s0 + n}]")
            elif name.endswith(".slots"):
                if not torch.equal(a[:ns], b[:ns]):
                    bad.append(name)
            elif not torch.equal(a, b):
                bad.append(name)
        if bad:
            self.stats["verify_mismatch"] += 1
            logger.warning("q36 mixed graphs verify: lean != metadata staging in %s", bad)

    def stage(self, attn_metadata: Any, input_batch: Any, count: bool = True) -> bool:

        if not self.groups:
            return self._fail("not warmed")
        if not isinstance(attn_metadata, dict):
            return self._fail("no metadata")
        mds = []
        for gid, prefix in self.group_prefix.items():
            md = attn_metadata.get(prefix)
            if md is None:
                return self._fail("no GDN metadata")
            mds.append((self.groups[gid], md))
        md0 = mds[0][1]
        if md0.num_decodes:
            return self._fail("non-spec decode rows")
        spec = md0.spec_sequence_masks is not None and md0.num_spec_decodes > 0
        ns = int(md0.num_spec_decodes) if spec else 0
        ns_tok = int(md0.num_spec_decode_tokens) if spec else 0
        nseq = int(md0.num_prefills)
        if spec:
            mask = md0.spec_sequence_masks_cpu
            if mask is None or not bool(mask[:ns].all()):
                return self._fail("spec rows not leading")
            if md0.q36_slots is None or md0.q36_rslots is None:
                return self._fail("no q36 slots")
        if ns > self.md:
            return self._fail("decode rows")
        if nseq == 0:

            return self._fail("no prefill rows")
        if nseq > self.q36_np:
            return self._fail("prefill rows > max")
        if self.q36 is not None and getattr(md0, "q36_prefill_pos0", None) is None:
            return self._fail("no q36 first positions")
        if nseq and (
            md0.prefill_query_start_loc is None
            or md0.prefill_state_indices is None
            or md0.prefill_has_initial_state is None
        ):
            return self._fail("prefill metadata")
        if nseq and md0.num_prefill_tokens >= CP_MIN_TOKENS:
            return self._fail("CP-sized prefill")
        n_req = ns + nseq
        qsl_np = input_batch.query_start_loc_np
        if n_req != input_batch.num_reqs or int(qsl_np[ns]) != ns_tok or (
            int(qsl_np[n_req]) != ns_tok + int(md0.num_prefill_tokens)
        ):
            return self._fail("row layout")
        ck = md0.checkpoint
        offsets = ck.offsets if ck is not None else None
        if offsets is not None:
            if len(offsets) != nseq:
                return self._fail("checkpoint rows")
            if any(o % CK_N for o in offsets):
                return self._fail("checkpoint offset not 128-aligned")
        for _, md in mds[1:]:
            ck_g = md.checkpoint
            if (ck_g.offsets if ck_g is not None else None) != offsets:
                return self._fail("checkpoint offsets differ across groups")
        i = self._host_slot()
        a32, a64 = self.host_np[i]
        o = self.off
        a32[0] = ns
        a32[1] = ns_tok
        q0 = o["qsl"]
        a32[q0 : q0 + nseq + 1] = qsl_np[ns : n_req + 1]
        a32[q0 + nseq + 1 : q0 + self.mp + 1] = qsl_np[n_req]
        c0 = o["ck_off"]
        a32[c0 : c0 + self.mp] = 0
        m0 = o["ck_map"]
        a32[m0 : m0 + self.cap] = -1
        qlens = np.diff(qsl_np[ns : n_req + 1]) if nseq else np.zeros(0, dtype=np.int32)
        a64[0] = 0
        if nseq:
            np.cumsum(qlens // CK_N, out=a64[1 : nseq + 1])
        a64[nseq + 1 :] = a64[nseq]
        if offsets is not None:
            a32[c0 : c0 + nseq] = offsets
            for r, off in enumerate(offsets):
                if off:
                    a32[m0 + int(a64[r]) + off // CK_N - 1] = r
        d0 = o["cu_dec"]
        a32[d0 : d0 + ns + 1] = qsl_np[: ns + 1]
        if self.q36 is not None:
            self.q36.write_host(a32, o, nseq, int(md0.num_prefill_tokens), ns_tok, None)
        self._form_bucket(a32, int(qsl_np[n_req]))
        self._write_dcap(a32, ns, nseq, None)
        self._upload(i)
        if self.q36 is not None:
            self.q36pos0[:nseq].copy_(md0.q36_prefill_pos0[:nseq])
        first = True
        for gb, md in mds:
            ck_g = md.checkpoint
            torch.ops.q36_ops.mixed_graph_stage_gdn(
                gb.cidx, gb.read_idx, gb.out_idx, gb.ck_rowblk, gb.ck_blocks, gb.slots,
                self.has_init if first else None, self.rslots if (first and ns) else None,
                md.prefill_state_indices if nseq else None, md.prefill_has_initial_state if nseq else None,
                ck_g.state_indices if (ck_g is not None and nseq) else None, self.ck_map,
                md.q36_slots if ns else None, md.q36_rslots if (first and ns) else None, nseq, ns, NULL_BLOCK_ID,
            )
            first = False
        if self.q36 is not None:
            self.q36.stage(self, nseq)
            if count:
                _stage_form(self)
        if count:
            self.stats["staged"] += 1
            self._maybe_log()
        return True
