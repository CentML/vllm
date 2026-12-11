# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm.q36 import flags_attention_kv as F
from vllm.q36.attention_kv import k8v4

logger = logging.getLogger(__name__)

_FP8 = torch.float8_e4m3fn

_REGISTRY: list[tuple[Any, Any]] = []

def allocate_side_pools(num_pages: int, device: torch.device) -> int:

    total = 0
    for hooks, attn in _REGISTRY:
        if hooks.k8v4 != "dual":
            continue
        v4 = torch.zeros((num_pages, hooks.ops.V4PT_PAGE_BYTES), dtype=torch.uint8, device=device)
        attn._q36_v4_cache = v4
        total += v4.numel()
    if total:
        logger.info("q36 attention-kv: FP4-V side pools, %d pages per target layer, %.2f GiB in all", num_pages,
                    total / (1 << 30))
    return total

def copy_side_pools(num_blocks: int, copies: Any) -> int:

    if not copies:
        return 0
    n = 0
    idx = None
    for hooks, attn in _REGISTRY:
        v4 = getattr(attn, "_q36_v4_cache", None)
        kv = getattr(attn, "kv_cache", None)
        if hooks.k8v4 != "dual" or v4 is None or not isinstance(kv, torch.Tensor):
            continue
        kpb, rem = divmod(kv.shape[0], num_blocks)
        if rem or kpb == 0:
            raise RuntimeError(f"q36 K8V4 dual: {kv.shape[0]} KV pages not a multiple of {num_blocks} blocks")
        if idx is None or idx[0] != kpb:
            pairs = torch.tensor([(int(c[0]), int(c[1])) for c in copies], dtype=torch.int64)
            off = torch.arange(kpb, dtype=torch.int64)
            src = (pairs[:, 0:1] * kpb + off).reshape(-1).to(v4.device, non_blocking=True)
            dst = (pairs[:, 1:2] * kpb + off).reshape(-1).to(v4.device, non_blocking=True)
            idx = (kpb, src, dst)
        v4.index_copy_(0, idx[2], v4.index_select(0, idx[1]))
        n += 1
    return n

def _rope_ok(m: Any) -> bool:
    r = m.rotary_emb
    if not getattr(r, "is_neox_style", False) or getattr(r, "rotary_dim", None) != 64:
        return False
    base = getattr(r, "base", None)
    if base is not None and float(base) != 1e7:
        return False

    sec = getattr(r, "mrope_section", None)
    return not sec or getattr(r, "mrope_interleaved", False)

class AttnHooks:
    def __init__(self, m: Any, prefix: str, tp4: bool = False):
        from vllm.q36.attention_kv import ops

        self.is_tp4 = tp4
        if tp4:
            from vllm.q36.tp4.sampler import ensure_tp4_ops

            ensure_tp4_ops(required=True)
        else:
            ops.ensure()
        self.ops = ops
        self.num_heads = 4 if tp4 else 16
        self.num_kv_heads = 1 if tp4 else 2
        self.prefix = prefix
        self.is_mtp = ".mtp." in f".{prefix}." or prefix.startswith("mtp")
        self.prep = bool(F.PREP)
        self.gate_quant = bool(F.GATE_QUANT)
        self.kv4 = self.is_mtp and bool(F.KV4_MTP)
        self.k8v4 = "" if (self.is_mtp or tp4) else F.K8V4.get()
        self.tpb4_min = F.prep_tpb4_min_tokens()
        from vllm.q36 import flags_highconc as HC

        parts = HC.ATTN_PDL.get()
        self.pdl_prep, self.pdl_gate = "prep" in parts, "gate" in parts
        self._checked = False
        self._mxfp8_o = None
        m.attn._q36_kv4 = self.kv4
        m.attn._q36_k8v4 = self.k8v4
        m.attn._q36_tp4 = tp4
        _REGISTRY.append((self, m.attn))

    @classmethod
    def create(cls, m: Any, prefix: str) -> AttnHooks | None:
        if not (F.PREP or F.GATE_QUANT or F.KV4_MTP or F.K8V4.get()):
            return None
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.q36.tp4 import runtime as tp4_rt

        tp = get_tensor_model_parallel_world_size()
        is_tp1 = (tp == 1 and m.num_heads == 16 and m.num_kv_heads == 2)
        is_tp4 = (tp == 4 and tp4_rt.attn_enabled() and m.num_heads == 4 and m.num_kv_heads == 1)
        geom = (
            (is_tp1 or is_tp4)
            and m.head_dim == 256
            and m.attn_output_gate
            and _rope_ok(m)
            and abs(float(getattr(m.q_norm, "variance_epsilon", 1e-6)) - 1e-6) < 1e-12
            and abs(float(getattr(m.k_norm, "variance_epsilon", 1e-6)) - 1e-6) < 1e-12
        )
        if not geom:
            logger.warning("q36 attention-kv: %s is not the Qwen3.6 TP1/TP4 geometry; stock attention path", prefix)
            return None
        from vllm.config import CompilationMode, get_current_vllm_config
        mode = get_current_vllm_config().compilation_config.mode
        if mode not in (None, CompilationMode.NONE):

            raise ValueError(f"q36 attention-kv model hooks (VLLM_Q36_ATTN_PREP / _GATE_QUANT / _KV4_MTP / _K8V4) "
                             f"need compilation mode NONE (the nightly default), got {mode}")
        if (F.KV4_MTP or F.K8V4.get()) and not F.PREP:
            raise ValueError("VLLM_Q36_ATTN_KV4_MTP / VLLM_Q36_ATTN_K8V4 write KV through attn_prep: set VLLM_Q36_ATTN_PREP=1")
        if F.K8V4.get() and not F.DIE_ATTN:
            raise ValueError(f"VLLM_Q36_ATTN_K8V4={F.K8V4.get()}: the FP4-V side pool is read by attn::decode_dl "
                             "(VLLM_Q36_ATTN_DIE=1)")
        if F.K8V4.get() == "single" and not F.KV4_MTP:

            raise ValueError("VLLM_Q36_ATTN_K8V4=single needs the NVFP4 MTP-layer KV (VLLM_Q36_ATTN_KV4_MTP=1)")
        if F.K8V4.get() == "dual":

            ktc = get_current_vllm_config().kv_transfer_config
            if ktc is not None:
                raise ValueError("VLLM_Q36_ATTN_K8V4=dual cannot run with a KV connector (its FP4-V side pools are not "
                                 f"in the KV blocks the connector moves: {ktc.kv_connector}); use single")
        return cls(m, prefix, tp4=is_tp4)

    def _o_proj_is_mxfp8(self, m: Any) -> bool:
        if self._mxfp8_o is None:
            from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
            from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

            self._mxfp8_o = get_input_quant_key(m.o_proj) == kMxfp8Dynamic

            if not self._mxfp8_o:
                from vllm.q36.moe_gemm.moe import takes_mxfp8

                self._mxfp8_o = takes_mxfp8(m.o_proj)
            logger.info("q36 attention-kv %s: o_proj input %s", self.prefix,
                        "MXFP8 (gate + act quant fused)" if self._mxfp8_o else "bf16 (q36 gate in place)")
        return self._mxfp8_o

    accepts_q36_rows = True

    accepts_q36_gather3 = True

    def forward(self, m: Any, positions: torch.Tensor, hidden_states: Any,
                q36_rows: torch.Tensor | None = None, q36_res: torch.Tensor | None = None) -> Any:
        qkv, _ = m.qkv_proj(hidden_states)
        T = qkv.shape[0]
        attn_out = None
        if self.prep:
            attn_out = self._prep_attention(m, qkv, positions, T)
        if attn_out is None:
            q, k, v, _gate = m._project_qkv_gate(qkv, positions)
            attn_out = m.attn(q, k, v)
        if q36_rows is not None:
            if q36_res is not None:
                from vllm.q36.mtp_tail2.kernels import gather3

                attn_out, qkv, q36_res = gather3(q36_rows, attn_out, qkv, q36_res)
            else:
                attn_out = attn_out.index_select(0, q36_rows)
                qkv = qkv.index_select(0, q36_rows)
            T = qkv.shape[0]
        if self.gate_quant and self._o_proj_is_mxfp8(m) and T > 0:
            from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
            from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
            from vllm.q36.moe_gemm import ops as mg_ops

            k = attn_out.shape[-1]
            lay = mg_ops.producer_layout(T, m.o_proj)
            xq, sf = mg_ops.empty_mxfp8(T, k, qkv.device, layout=lay)
            sf_arg = self.ops.SF_8X4 if lay == mg_ops.SF_R8C4 else self.ops.SF_128X4
            if self.is_tp4:
                torch.ops.q36_ops.tp4_attn_gate_quant(attn_out, qkv, xq, sf, T, sf_arg, self.pdl_gate)
            else:
                self.ops.gate_quant(attn_out, qkv, xq, sf, T, sf_arg, pdl=self.pdl_gate)
            x = QuantizedActivation(data=xq, scale=sf, orig_dtype=attn_out.dtype, orig_shape=attn_out.shape,
                                    quant_key=kMxfp8Dynamic)
        else:
            if self.is_tp4:
                torch.ops.q36_ops.tp4_attn_gate(attn_out, qkv, T, self.pdl_gate)
            else:
                self.ops.gate(attn_out, qkv, T, pdl=self.pdl_gate)
            x = attn_out
        out, _ = m.o_proj(x)
        return out if q36_res is None else (out, q36_res)

    def _prep_attention(self, m: Any, qkv: torch.Tensor, positions: torch.Tensor, T: int) -> torch.Tensor | None:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        sm = ctx.slot_mapping
        slots = sm.get(m.attn.layer_name) if isinstance(sm, dict) else None
        kv = m.attn.kv_cache
        if slots is None or not isinstance(kv, torch.Tensor) or kv.dim() != 4 or ctx.attn_metadata is None:
            return None
        if not self._checked:

            row = k8v4.CONTENT_BYTES if k8v4.single() else 512
            ok = kv.shape[1] == self.num_kv_heads and kv.shape[2] == 128 and kv.shape[3] * kv.element_size() == row
            ok = ok and kv.element_size() == 1 and kv.stride(3) == 1 and kv.stride(2) * kv.element_size() == row
            if not ok:
                raise RuntimeError(f"q36 attn_prep: unexpected KV cache view {tuple(kv.shape)} {kv.stride()} "
                                   f"{kv.dtype} for {m.attn.layer_name}; need [pages, {self.num_kv_heads}, 128, {row}] FP8")
            if self.k8v4 == "single":
                k8v4.check_layer_view(kv)
            from vllm.q36.attention_kv.fi_hooks import ImplHooks

            ImplHooks.check_unit_scales(m.attn)
            self._checked = True
            fmt = "NVFP4" if self.kv4 else ("K8 + FP4-V (single store)" if self.k8v4 == "single" else "FP8")
            logger.info("q36 attention-kv %s: attn_prep on (%s KV, page stride %d B)", m.attn.layer_name, fmt,
                        kv.stride(0) * kv.element_size())
        pos = positions[0] if positions.dim() == 2 else positions

        pdl = self.pdl_prep and pos.dtype == torch.int64
        if pos.dtype != torch.int64:
            pos = pos.long()
        q8 = torch.empty((T, self.num_heads, 256), dtype=_FP8, device=qkv.device)
        page_bytes = kv.stride(0) * kv.element_size()
        if self.is_tp4:
            torch.ops.q36_ops.tp4_attn_prep(
                qkv, m.q_norm.weight, m.k_norm.weight, pos, slots, kv, q8, T,
                1 if self.kv4 else 0, page_bytes, self.tpb4_min, pdl)
            return m.attn(q8.view(T, -1), None, None, output_dtype=torch.bfloat16)
        if self.k8v4 == "single":

            kp, v4, pb = k8v4.pool_views(kv)
            img = img_slots = None
            md = ctx.attn_metadata.get(m.attn.layer_name) if isinstance(ctx.attn_metadata, dict) else None
            if k8v4.prep_writes_image(md):
                st = k8v4.state(kv.device)
                img, img_slots = st.scratch, st.img_slots
            self.ops.prep(qkv, m.q_norm.weight, m.k_norm.weight, pos, slots, kp, q8, T,
                          kv_format=self.ops.KV_K8V4_SINGLE, page_bytes=pb, v4_cache=v4, v4_page_bytes=pb, img=img,
                          img_slots=img_slots, tpb4_min=self.tpb4_min, pdl=pdl)
            return m.attn(q8.view(T, -1), None, None, output_dtype=torch.bfloat16)
        v4 = self._side_pool(m, kv) if self.k8v4 == "dual" else None
        self.ops.prep(qkv, m.q_norm.weight, m.k_norm.weight, pos, slots, kv, q8, T,
                      kv_format=self.ops.KV_NVFP4 if self.kv4 else self.ops.KV_FP8, page_bytes=page_bytes,
                      v4_cache=v4, tpb4_min=self.tpb4_min, pdl=pdl)
        return m.attn(q8.view(T, -1), None, None, output_dtype=torch.bfloat16)

    def _side_pool(self, m: Any, kv: torch.Tensor) -> torch.Tensor:

        v4 = getattr(m.attn, "_q36_v4_cache", None)
        if v4 is None or v4.shape[0] < kv.shape[0]:

            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("q36 K8V4 dual: side pool first needed under CUDA-graph capture")
            v4 = torch.zeros((kv.shape[0], self.ops.V4PT_PAGE_BYTES), dtype=torch.uint8, device=kv.device)
            m.attn._q36_v4_cache = v4
            logger.info("q36 attention-kv %s: FP4-V side pool %d pages (%.2f GiB)", m.attn.layer_name, kv.shape[0],
                        v4.numel() / (1 << 30))
        return v4
