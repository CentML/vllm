# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

@functools.cache
def _fi():
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
    from flashinfer.fused_moe.da_moe import DABody
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
    from flashinfer.tllm_enums import (
        DtypeTrtllmGen,
        Fp8QuantizationType,
        RoutingInputMode,
        WeightLayout,
    )

    try:
        from flashinfer.fused_moe.core import TrtllmMoERunner
    except ImportError:  # pragma: no cover
        from flashinfer.fused_moe.backends.trtllm.sm100_runner import MoERunner as TrtllmMoERunner

    class NS:
        pass

    ns = NS()
    ns.module = get_trtllm_moe_sm100_module()
    ns.DABody = DABody
    ns.Inputs = MoeRunnerInputs
    ns.Dtype = DtypeTrtllmGen
    ns.Fp8Q = Fp8QuantizationType
    ns.RIM = RoutingInputMode
    ns.WL = WeightLayout
    ns.Runner = TrtllmMoERunner
    return ns

@dataclass
class ExpertWeights:

    w13: torch.Tensor
    w13_sf: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    quant: str
    hidden: int
    inter: int
    num_experts: int
    gemm1_alpha: torch.Tensor | None = None
    gemm1_beta: torch.Tensor | None = None
    gemm1_clamp_limit: torch.Tensor | None = None
    activation_type: int = 3
    extra: dict = field(default_factory=dict)

    def view(self, num_experts: int) -> ExpertWeights:

        if num_experts == self.num_experts:
            return self
        cut = lambda t: None if t is None else t[:num_experts]  # noqa: E731
        return ExpertWeights(cut(self.w13), cut(self.w13_sf), cut(self.w2), cut(self.w2_sf), self.quant,
                             self.hidden, self.inter, num_experts, cut(self.gemm1_alpha), cut(self.gemm1_beta),
                             cut(self.gemm1_clamp_limit), self.activation_type, self.extra)

class Body:

    def __init__(self, w: ExpertWeights, top_k: int, tile: int, cfg: int, capacity: int, pdl: bool):
        fi = _fi()
        self.top_k, self.tile, self.cfg, self.capacity, self.pdl = top_k, tile, cfg, capacity, pdl
        self.quant = w.quant
        dt_w = fi.Dtype.MxE2m1 if w.quant == "mxfp4" else fi.Dtype.MxE4m3
        fp8q = fi.Fp8Q.NoneFp8 if w.quant == "mxfp4" else fi.Fp8Q.MxFp8
        self.runner = fi.Runner(
            fi.module.moe_op, top_k=top_k, num_local_experts=w.num_experts, dtype_act=fi.Dtype.MxE4m3,
            dtype_weights=dt_w, fp8_quantization_type=fp8q, hidden_size=w.hidden, intermediate_size=w.inter,
            activation_type=w.activation_type, weight_layout=fi.WL.MajorK, use_shuffled_weight=True,
            num_experts=w.num_experts)
        self.body_runner = fi.module.DABodyRunner(self.runner)
        self.body = fi.DABody(tactic=cfg, tile_n=tile)
        self.kwargs = self.make_kwargs(w, pdl)

        self.finalize = w.quant == "mxfp8"
        self.kwargs["do_finalize"] = self.finalize
        self.fc2_index = 2 if w.quant == "mxfp8" else 4
        self.out = torch.empty((capacity, w.hidden), dtype=torch.bfloat16, device=w.w13.device) \
            if self.finalize else None
        self.workspace = None
        self.fc2: torch.Tensor | None = None
        self.shared: SharedWorkspace | None = None

    @staticmethod
    def make_kwargs(w: ExpertWeights, pdl: bool) -> dict:
        fi = _fi()
        return dict(
            workspace_buffer=None, routing_input_mode=fi.RIM.UnpackedPrecomputed, num_experts=w.num_experts,
            routing_bias=None, gemm1_weights=w.w13, gemm1_weights_scale=w.w13_sf, gemm1_bias=None,
            gemm1_alpha=w.gemm1_alpha, gemm1_beta=w.gemm1_beta, gemm1_clamp_limit=w.gemm1_clamp_limit,
            gemm2_weights=w.w2, gemm2_weights_scale=w.w2_sf, gemm2_bias=None, output1_scale_scalar=None,
            output1_scale_gate_scalar=None, output2_scale_scalar=None, n_group=None, topk_group=None,
            local_expert_offset=0, local_num_experts=w.num_experts, routed_scaling_factor=None,
            routing_method_type=1, use_shuffled_weight=True, weight_layout=fi.WL.MajorK, enable_pdl=pdl,
            do_finalize=False, num_fused_shared_experts=0, norm_topk_prob=True, routing_replay_out=None,
            valid_hidden_size=None, valid_intermediate_size=None, localized_weights=[], localized_streams=[])

    def _inputs(self, rb, t: int):
        fi = _fi()
        return fi.Inputs(
            output=self.out[:t] if self.finalize else rb.xq.new_empty((t, 0), dtype=torch.bfloat16),
            routing_logits=None, topk_ids=rb.packed[:t],
            expert_weights=rb.expw[:t], hidden_states=rb.xq[:t],

            hidden_states_scale=rb.xsf_fi(t) if self.quant == "mxfp4" else rb.xsf[: t * (rb.xq.shape[1] // 32)],
            gemm1_lora_delta=None, per_token_scale=None).to_list()

    def prepare(self, rb) -> None:

        assert rb.t >= self.capacity and rb.tile == self.tile
        self.workspace = self.body_runner.prepare_body(self._inputs(rb, self.capacity), self.body,
                                                       rb.slot(self.capacity), **self.kwargs)
        f = self.workspace[self.fc2_index]
        self.fc2 = f if isinstance(f, torch.Tensor) else torch.from_dlpack(f)

    def prepare_shared(self, rb, shared: SharedWorkspace) -> None:

        assert rb.t >= self.capacity and rb.tile == self.tile
        own = tuple(_as_tensor(f) for f in self.body_runner.prepare_body(
            self._inputs(rb, self.capacity), self.body, rb.slot(self.capacity), **self.kwargs))
        self.shared = shared.adopt(own)
        if self.shared is None:
            self.workspace = own
            self.fc2 = own[self.fc2_index]
            return
        if self.finalize:
            self.out = shared.output(self.capacity, self.out)

    @property
    def _ws(self):
        return self.workspace if self.shared is None else self.shared.fields

    def run(self, rb, t: int, w: ExpertWeights) -> torch.Tensor:

        kw = self.kwargs
        kw["gemm1_weights"], kw["gemm1_weights_scale"] = w.w13, w.w13_sf
        kw["gemm2_weights"], kw["gemm2_weights_scale"] = w.w2, w.w2_sf
        kw["gemm1_alpha"], kw["gemm1_beta"], kw["gemm1_clamp_limit"] = w.gemm1_alpha, w.gemm1_beta, w.gemm1_clamp_limit
        ws = self._ws
        if self.shared is not None and not self.shared.frozen and torch.cuda.is_current_stream_capturing():
            self.shared.freeze()
        self.body_runner.forward_from_metadata(self._inputs(rb, t), self.body, rb.slot(t), ws, **kw)
        return ws[self.fc2_index] if ws is not self.workspace else self.fc2

def _as_tensor(f) -> torch.Tensor:
    return f if isinstance(f, torch.Tensor) else torch.from_dlpack(f)

class SharedWorkspace:

    def __init__(self):
        self.fields: tuple[torch.Tensor, ...] | None = None
        self.out: torch.Tensor | None = None
        self.frozen = False

    def bytes(self) -> int:
        n = 0 if self.fields is None else sum(f.numel() * f.element_size() for f in self.fields)
        return n + (0 if self.out is None else self.out.numel() * self.out.element_size())

    def fits(self, own) -> bool:
        return self.fields is not None and len(own) == len(self.fields) and all(
            o.dtype == s.dtype and o.numel() <= s.numel() for o, s in zip(own, self.fields))

    def adopt(self, own) -> SharedWorkspace | None:

        if self.fields is None:
            self.fields = own
            return self
        if self.fits(own):
            return self
        if self.frozen or len(own) != len(self.fields) or any(o.dtype != s.dtype for o, s in zip(own, self.fields)):
            return None
        self.fields = tuple(o if o.numel() > s.numel() else s for o, s in zip(own, self.fields))
        return self

    def output(self, rows: int, cur: torch.Tensor | None) -> torch.Tensor:

        if self.out is None or (self.out.shape[0] < rows and not self.frozen):
            self.out = cur if cur is not None and cur.shape[0] >= rows else torch.empty(
                (rows, HIDDEN_OUT), dtype=torch.bfloat16, device=cur.device if cur is not None else "cuda")
        return self.out if self.out.shape[0] >= rows else cur

    def freeze(self) -> None:
        self.frozen = True

HIDDEN_OUT = 2048

class BodyCache:

    def __init__(self):
        self._bodies: dict[tuple, Body] = {}
        self._shared: dict[tuple, SharedWorkspace] = {}

    def shared_workspace(self, quant: str, device) -> SharedWorkspace:
        key = (quant, torch.device(device).index)
        s = self._shared.get(key)
        if s is None:
            s = self._shared[key] = SharedWorkspace()
        return s

    def freeze(self) -> None:
        for s in self._shared.values():
            s.freeze()

    def shared_bytes(self) -> dict:
        return {k: s.bytes() for k, s in self._shared.items()}

    def get(self, w: ExpertWeights, top_k: int, rb, t: int, cfg: int, pdl: bool, capacity: int | None = None
            ) -> Body:
        key = (w.quant, top_k, w.num_experts, rb.tile, cfg, pdl)
        b = self._bodies.get(key)
        if b is None or b.capacity < t:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"q36 MoE body for T={t} not prepared before graph capture ({key[:5]})")
            if capacity is not None:
                b = Body(w, top_k, rb.tile, cfg, max(capacity, t), pdl)
                b.prepare_shared(rb, self.shared_workspace(w.quant, w.w13.device))
            else:
                b = Body(w, top_k, rb.tile, cfg, t, pdl)
                b.prepare(rb)
            self._bodies[key] = b
        return b

_CACHE = BodyCache()

def body_cache() -> BodyCache:
    return _CACHE
