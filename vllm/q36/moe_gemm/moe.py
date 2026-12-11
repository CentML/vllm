# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.q36 import flags_moe_gemm as F
from vllm.q36 import flags_moe_large as FL

logger = init_logger(__name__)

TOP_K = 8
HIDDEN = 2048
INTER = 512
FUSED_MAX_T = 768
HIST_MAX_T = 32
EXPERT_PREFETCH_MIN_T = 4
WEIGHT_PREFETCH_T = (24, 90)

def pdl() -> bool:
    return bool(F.PDL)

def large_max_t(max_num_batched_tokens: int) -> int:

    v = int(FL.MOE_LARGE.get())
    if v <= 0:
        return 0
    cap = max_num_batched_tokens if v == 1 else v
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        sizes = cfg.compilation_config.cudagraph_capture_sizes if cfg is not None else None
        if sizes:
            cap = max(int(cap or 0), int(max(sizes)))
    except Exception:  # noqa: BLE001
        pass
    cap = min(int(cap or 0), 32768)
    return cap if cap > FUSED_MAX_T else 0

class SideStream:

    def __init__(self):
        self.stream: torch.cuda.Stream | None = None
        self.open = False
        self._fork = None
        self._join = None

    def fork(self) -> torch.cuda.Stream:
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        main = torch.cuda.current_stream()
        ev = torch.cuda.Event()
        ev.record(main)
        self.stream.wait_event(ev)
        self.open = True
        return self.stream

    def record_join(self) -> None:
        self._join = torch.cuda.Event()
        self._join.record(self.stream)

    def join(self) -> None:
        if self.open:
            if self._join is None:
                self.record_join()
            torch.cuda.current_stream().wait_event(self._join)
            self.open = False
            self._join = None

_SIDE: dict[int, SideStream] = {}

def side() -> SideStream:
    d = torch.cuda.current_device()
    s = _SIDE.get(d)
    if s is None:
        s = _SIDE[d] = SideStream()
    return s

def in_breakable_capture() -> bool:

    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:  # pragma: no cover
        return False
    cap = BreakableCUDAGraphCapture.current()
    if cap is None or not cap._capturing:
        return False
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return False
    return True

@dataclass
class Q36MoeOut:

    fc2: torch.Tensor
    exp2perm: torch.Tensor
    expw: torch.Tensor
    shared: torch.Tensor | None
    x: torch.Tensor
    w_gate: torch.Tensor
    m: int
    top_k: int = TOP_K

    @property
    def shape(self):
        return torch.Size((self.m, HIDDEN))

    @property
    def dtype(self):
        return torch.bfloat16

    @property
    def device(self):
        return self.x.device

    def finalize(self) -> torch.Tensor:

        from vllm.q36.moe_gemm import ops

        _, _, y = ops.combine(self.fc2, self.exp2perm, self.expw, self.shared, self.x, self.w_gate, None, None, 0.0,
                              self.m, self.top_k, write_y=True, quant_k=None, pdl=pdl())
        return y

    def combine_norm(self, residual: torch.Tensor, norm, quant_k: int | None, write_y: bool, consumer=None):

        from vllm.q36.moe_gemm import ops

        return ops.combine(self.fc2, self.exp2perm, self.expw, self.shared, self.x, self.w_gate, residual,
                           norm.weight, norm.variance_epsilon, self.m, self.top_k, write_y=write_y, quant_k=quant_k,
                           pdl=pdl(), consumer=consumer)

_IDENT: dict = {}
_IDENT_OLD: list = []

def _identity(t: int, device) -> tuple[torch.Tensor, torch.Tensor]:

    d = torch.device(device).index
    cur = _IDENT.get(d)
    if cur is None or cur[0].numel() < t:
        assert not torch.cuda.is_current_stream_capturing(), "q36 MoE identity map not allocated before capture"
        if cur is not None:
            _IDENT_OLD.append(cur)
        n = max(t, FUSED_MAX_T)
        cur = _IDENT[d] = (torch.arange(n, dtype=torch.int32, device=device),
                           torch.ones((n, 1), dtype=torch.bfloat16, device=device))
    return cur[0][:t], cur[1][:t]

def mxfp8_activation(q, sf, m: int, k: int):
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    return QuantizedActivation(data=q, scale=sf, orig_dtype=torch.bfloat16, orig_shape=torch.Size((m, k)),
                               quant_key=kMxfp8Dynamic)

def takes_mxfp8(linear) -> bool:

    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    if linear is None or getattr(linear, "requires_unquantized_input", False):
        return False
    if get_input_quant_key(linear) == kMxfp8Dynamic:
        return True
    from vllm.q36.moe_gemm.dense import is_cutedsl_mxfp8

    return is_cutedsl_mxfp8(linear)

def norm_fused(norm, x, residual, linear, write_y: bool):

    if isinstance(x, Q36MoeOut):
        quant = takes_mxfp8(linear)
        q, sf, y = x.combine_norm(
            residual, norm, HIDDEN if quant else None, write_y or not quant, consumer=linear if quant else None
        )
        return (mxfp8_activation(q, sf, x.m, HIDDEN) if quant else None), y, residual
    if not F.NORM_QUANT or not takes_mxfp8(linear) or x.shape[-1] != HIDDEN:
        return None
    from vllm.q36.moe_gemm import ops

    m = x.shape[0]
    q, sf, y = ops.add_rmsnorm_quant(
        x, residual, norm.weight, norm.variance_epsilon, write_y, pdl=pdl(), consumer=linear
    )
    return mxfp8_activation(q, sf, m, HIDDEN), y, (x if residual is None else residual)

def norm_plain(norm, x, residual):

    if not isinstance(x, Q36MoeOut):
        return None
    _, _, y = x.combine_norm(residual, norm, None, True)
    return y, residual

def embed_norm_fused(embed_tokens, input_ids: torch.Tensor | None, layer0):

    if not F.EMBED_NORM_QUANT or not F.NORM_QUANT or input_ids is None:
        return None
    if input_ids.dim() != 1 or not input_ids.is_cuda or input_ids.dtype not in (torch.int32, torch.int64):
        return None
    m = input_ids.shape[0]
    if m == 0 or m >= 1024:
        return None
    rep_w = getattr(embed_tokens, "_q36_replicated_weight", None)
    if rep_w is None and getattr(embed_tokens, "tp_size", 1) == 4:
        from vllm.q36.tp4 import runtime as tp4_rt

        if tp4_rt.moe_enabled() and not torch.cuda.is_current_stream_capturing():
            rep_w = tp4_rt.replicate_embedding(embed_tokens)
    table = rep_w if rep_w is not None else getattr(embed_tokens, "weight", None)
    if table is None or not table.is_cuda or table.dtype != torch.bfloat16 or table.shape[-1] != HIDDEN:
        return None
    if rep_w is None and (getattr(embed_tokens, "tp_size", 1) != 1 or getattr(embed_tokens, "num_embeddings_padding", 0) != 0):
        return None
    if not getattr(layer0, "_q36_mg_done", False):
        from vllm.q36.moe_gemm.install import ensure_installed

        ensure_installed(layer0)
    norm = getattr(layer0, "input_layernorm", None)
    if norm is None or getattr(norm, "reduce_inputs", False) or norm.weight.dtype != torch.bfloat16:
        return None
    is_gdn = getattr(layer0, "layer_type", None) == "linear_attention"
    in_proj = layer0.linear_attn.in_proj_qkvz if is_gdn else layer0.self_attn.qkv_proj
    if not takes_mxfp8(in_proj):
        return None
    from vllm.q36.moe_gemm import ops

    if not ops.ensure():
        return None
    q, sf, y, residual = ops.embed_rmsnorm_quant(
        table.contiguous() if not table.is_contiguous() else table,
        input_ids.contiguous() if not input_ids.is_contiguous() else input_ids,
        norm.weight,
        norm.variance_epsilon,
        write_y=is_gdn,
        pdl=pdl(),
        consumer=in_proj,
    )
    return mxfp8_activation(q, sf, m, HIDDEN), y, residual

class Q36MoE:

    def __init__(self, block, prefix: str, fold_weights=None, is_mtp: bool = False):
        from vllm.q36.moe_gemm import experts as ex
        from vllm.q36.moe_gemm import route_ops

        route_ops.apply_flags()
        self.block = block
        self.prefix = prefix
        self.is_mtp = is_mtp
        routed = block.experts.routed_experts
        fe = routed.quant_method.moe_kernel.fused_experts
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        self.inter = INTER // tp
        quant = "mxfp4" if "Mxfp4" in type(fe).__name__ else "mxfp8"
        self.weights = ex.ExpertWeights(
            routed.w13_weight, routed.w13_weight_scale, routed.w2_weight, routed.w2_weight_scale, quant, HIDDEN,
            self.inter, routed.w13_weight.shape[0], getattr(fe, "gemm1_alpha", None), getattr(fe, "gemm1_beta", None),
            getattr(fe, "gemm1_clamp_limit", None))
        self.gate_w = block.gate.weight
        self.shared_gate_w = block.shared_expert_gate.weight.view(-1)
        self.shared = block.shared_expert
        self.combine = bool(F.MOE_COMBINE)
        self.fold_weights = fold_weights
        self.fold_max_t = F.shared_fold_max_t() if F.MOE_SHARED_FOLD and fold_weights is not None else 0
        self.side_ctas = int(F.SIDE_GEMM_MAX_CTAS.get())
        self.hist = torch.zeros(1 + 32 * 9, dtype=torch.int32, device=self.gate_w.device)
        self.expert_prefetch = bool(F.EXPERT_PREFETCH) and quant == "mxfp4" and fold_weights is not None
        self.calls = {"q36": 0, "stock": 0, "folded": 0, "large": 0}

        self.large_max_t = large_max_t(int(getattr(getattr(routed, "moe_config", None), "max_num_tokens", 0) or 0))
        self.max_t = max(FUSED_MAX_T, self.large_max_t)
        self.shared_ws = bool(FL.MOE_LARGE)
        self.mxfp8_finalized = bool(FL.MOE_MXFP8_FINALIZED) and quant == "mxfp8"

    _route_bufs: dict = {}

    def route_buffers(self, tile: int, fold: bool, t: int = 0):

        from vllm.q36.moe_gemm import routing

        large = t > FUSED_MAX_T
        dev = torch.cuda.current_device()
        key = (tile, fold, self.large_max_t if large else 0, dev)
        rb = Q36MoE._route_bufs.get(key)
        if rb is None:
            cap = self.large_max_t if large else FUSED_MAX_T
            share = None
            if large:
                share = next((b for (_, f, lg, d), b in Q36MoE._route_bufs.items()
                              if f == fold and lg == cap and d == dev), None)
            rb = routing.RouteBuffers.allocate(cap, TOP_K, tile, fold, self.gate_w.device, share=share)
            Q36MoE._route_bufs[key] = rb
        return rb

    def body(self, w, kk: int, rb, t: int, cfg: int):
        from vllm.q36.moe_gemm import experts as ex

        if self.shared_ws:
            return ex.body_cache().get(w, kk, rb, t, cfg, pdl(), capacity=rb.t)
        return ex.body_cache().get(w, kk, rb, FUSED_MAX_T, cfg, pdl())

    def folded(self, t: int) -> bool:
        return 0 < t <= self.fold_max_t

    def prepare_bodies(self) -> int:

        from vllm.q36.moe_gemm import tune

        if self.mxfp8_finalized:
            _identity(self.max_t, self.gate_w.device)
        seen = set()
        ts = list(range(1, FUSED_MAX_T + 1))
        if self.large_max_t > FUSED_MAX_T:

            tune.baseline_large(self)
            ts += sorted({g for g in tune.grid(self.large_max_t) if g > FUSED_MAX_T} | {FUSED_MAX_T + 1})
        for t in ts:
            fold = self.folded(t)
            w = self.fold_weights if fold else self.weights
            kk = TOP_K + (1 if fold else 0)
            tile, cfg = self.tactic(t, kk, w.num_experts)
            key = (fold, tile, cfg, t > FUSED_MAX_T)
            if key in seen:
                continue
            seen.add(key)
            self.body(w, kk, self.route_buffers(tile, fold, t), t, cfg)
        return len(seen)

    def tactic(self, t: int, kk: int, dom: int) -> tuple[int, int]:
        from vllm.q36.moe_gemm import routing, tune

        tuned = tune.moe_tactic(self.weights.quant, t, kk)
        if tuned is not None and tuned[0] in tune.TILES:
            return tuned
        return routing.heuristic_tile(t, kk, dom), -1

    def run_shared(self, xq, x) -> torch.Tensor:

        from vllm.q36.moe_gemm import ops

        gu, _ = self.shared.gate_up_proj(xq if xq is not None else x)
        m = gu.shape[0]
        if F.NORM_QUANT and takes_mxfp8(self.shared.down_proj):
            q, sf = ops.act_quant(gu, self.inter, src=ops.SRC_SILU_MUL, pdl=pdl())
            h = mxfp8_activation(q, sf, m, self.inter)
        else:
            h = self.shared.act_fn(gu)
        out, _ = self.shared.down_proj(h)
        return out

    def forward(self, x: torch.Tensor, xq=None):

        from vllm.q36.moe_gemm import routing

        t = x.shape[0]
        sd = side()
        if t == 0 or t > self.max_t:
            sd.join()
            self.calls["stock"] += 1
            return None
        fold = self.folded(t)
        w = self.fold_weights if fold else self.weights
        kk = TOP_K + (1 if fold else 0)
        tile, cfg = self.tactic(t, kk, w.num_experts)
        rb = self.route_buffers(tile, fold, t)
        sh_out = None
        if not fold:
            if self.side_ctas > 0:
                s = sd.fork()
                with torch.cuda.stream(s):
                    sh_out = self.run_shared(xq, x)
                sd.record_join()
            else:
                sh_out = self.run_shared(xq, x)
        hist = self.hist if (fold and t <= HIST_MAX_T) else None
        routing.route(rb, x, self.gate_w, TOP_K, fold, hist=hist, pdl=pdl())
        if fold and self.combine:
            push_out = self._try_fc2_push(w, rb, x, t, tile)
            if push_out is not None:
                sd.join()
                self.calls["folded"] += 1
                return push_out
        body = self.body(w, kk, rb, t, cfg)
        fc2 = body.run(rb, t, w)
        sd.join()
        self.calls["folded" if fold else ("large" if t > FUSED_MAX_T else "q36")] += 1
        if self.mxfp8_finalized and not fold and body.finalize:

            ident, ones = _identity(t, x.device)
            out = Q36MoeOut(body.out, ident, ones, sh_out, x, self.shared_gate_w, t, top_k=1)
        else:
            out = Q36MoeOut(fc2, rb.exp2perm, rb.expw, sh_out, x, self.shared_gate_w, t)
        return out if self.combine else out.finalize()

    def can_router_norm(self, h, residual: torch.Tensor | None, norm) -> bool:

        if not F.MOE_ROUTER_NORM or residual is None:
            return False
        from vllm.q36.tp4.norm import Q36PushedOut

        if isinstance(h, Q36PushedOut):
            t = h.m
            return (self.folded(t) and t <= 16 and residual.dtype == torch.bfloat16
                    and norm.weight.dtype == torch.bfloat16 and residual.is_contiguous()
                    and residual.shape == (t, HIDDEN))
        if getattr(norm, "reduce_inputs", False):
            return False
        if not isinstance(h, torch.Tensor) or h.dim() != 2 or h.shape[1] != HIDDEN:
            return False
        t = h.shape[0]
        if not (0 < t <= self.fold_max_t and t <= 16):
            return False
        return (h.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16 and norm.weight.dtype == torch.bfloat16
                and h.is_contiguous() and residual.is_contiguous() and h.shape == residual.shape)

    def forward_router_norm(self, h, residual: torch.Tensor, norm):

        from vllm.q36.moe_gemm import routing
        from vllm.q36.tp4.norm import Q36PushedOut

        pushed = isinstance(h, Q36PushedOut)
        t = h.m if pushed else h.shape[0]
        sd = side()
        w = self.fold_weights
        kk = TOP_K + 1
        tile, cfg = self.tactic(t, kk, w.num_experts)
        rb = self.route_buffers(tile, True, t)
        hist = self.hist if t <= HIST_MAX_T else None
        x_out = torch.empty((t, HIDDEN), dtype=torch.bfloat16, device=residual.device)
        if pushed:
            from vllm.q36.tp4 import comm as tp4_comm

            ctx = tp4_comm.get_comm()
            tp4_comm.router_route_norm_pushed(
                ctx.hidden, x_out, residual, norm.weight, norm.variance_epsilon, self.gate_w,
                rb.xq[:t], rb.xsf[: t * (HIDDEN // 32)], rb.expw[:t], rb.exp2perm, rb.perm2tok,
                rb.cta_batch, rb.cta_limit, rb.total_padded, rb.non_exiting, rb.packed[:t], hist,
                TOP_K, rb.tile, True, pdl=pdl())
        else:
            routing.router_route_norm(rb, x_out, residual, h, norm.weight, norm.variance_epsilon, self.gate_w, TOP_K,
                                      rb.tile, True, hist=hist, pdl=pdl())
        if self.combine:
            push_out = self._try_fc2_push(w, rb, x_out, t, tile)
            if push_out is not None:
                sd.join()
                self.calls["folded"] += 1
                return push_out
        body = self.body(w, kk, rb, t, cfg)
        fc2 = body.run(rb, t, w)
        sd.join()
        self.calls["folded"] += 1
        out = Q36MoeOut(fc2, rb.exp2perm, rb.expw, None, x_out, self.shared_gate_w, t)
        return out if self.combine else out.finalize()
    def _try_fc2_push(self, w, rb, x_out: torch.Tensor, t: int, tile: int):
        from vllm.q36 import flags_tp4 as FT
        from vllm.q36.tp4 import runtime as tp4_rt

        if not (tp4_rt.fc2_push_enabled() and t <= int(FT.TP4_FC2_PUSH_MAX_T.get()) and tile == 8):
            return None
        from vllm.q36.tp4 import fc1_only

        if not fc1_only.ensure_fc1():
            return None
        return fc1_only.run_fc1_for_push(w, rb, x_out, self.shared_gate_w, t, TOP_K, pdl())

    def mixer_prefetch(self, t: int) -> None:

        if not (self.expert_prefetch and self.folded(t) and EXPERT_PREFETCH_MIN_T <= t <= HIST_MAX_T):
            return
        from vllm.q36.moe_gemm import ops

        fw = self.fold_weights
        s = side().fork()
        with torch.cuda.stream(s):
            ops.prefetch_hist(self.hist, fw.w13, fw.w13_sf, t, TOP_K, 257)
        side().record_join()

def weight_prefetch(linear, t: int) -> None:

    if not (WEIGHT_PREFETCH_T[0] <= t <= WEIGHT_PREFETCH_T[1]):
        return
    from vllm.q36.moe_gemm import ops

    s = side().fork()
    with torch.cuda.stream(s):
        ops.prefetch_l2([linear.weight, linear.weight_scale])
    side().record_join()
