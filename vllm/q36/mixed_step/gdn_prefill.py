# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

import torch

from vllm.q36.mixed_step.ops import export_conv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

CP_MIN_TOKENS = 8192

from vllm.q36.flags_r6_prefill import R6_PREFILL_LAYER_LEAN as _R6_LL_FLAG  # noqa: E402

_R6_LAYER_LEAN = bool(_R6_LL_FLAG)
from vllm.q36.flags_r6_prefill import R6_PREFILL_NORM_FAST as _R6_NF_FLAG  # noqa: E402

_R6_NORM_FAST = bool(_R6_NF_FLAG)
_UNSUPPORTED = False

_SEEN: list = [None]

class StepPrefill:

    __slots__ = (
        "T", "nseq", "qsl", "cidx", "has_init", "pqsl", "pidx", "phas", "plan", "ckpt", "q", "k", "v", "g", "beta",
        "ckbuf", "read_idx", "out_idx", "ck_blocks", "scale", "layers", "fi_ws", "q36",
    )

def _sm100():
    from flashinfer.gdn_kernels.blackwell.gdn_prefill import chunk_gated_delta_rule_sm100

    return chunk_gated_delta_rule_sm100

class LeanGdnPrefill:
    def __init__(self, slot: bool, q36_norm: bool):
        self.slot = slot
        self.q36_norm = q36_norm
        self._compiled: dict[tuple[int, bool], Any] = {}
        self._cu_streams: dict[int, Any] = {}
        self.q36_export = True
        if slot:
            from vllm.q36.mixed_step.ops import ensure_ops

            ensure_ops()
            self._hook_flashinfer()
        self.kernel = _sm100()
        self.stats = {"steps": 0, "layers": 0, "unsupported": 0, "warmups": 0}
        self._warmed: set[int] = set()

    def _cu_stream(self, stream: torch.cuda.Stream) -> Any:
        h = stream.cuda_stream
        cs = self._cu_streams.get(h)
        if cs is None:
            cs = self._cu_streams[h] = self._custream(h)
        return cs

    def _cu_stream_h(self, h: int) -> Any:
        cs = self._cu_streams.get(h)
        if cs is None:
            cs = self._cu_streams[h] = self._custream(h)
        return cs

    def _hook_flashinfer(self) -> None:

        import cuda.bindings.driver as cuda
        from flashinfer.cute_dsl.utils import get_num_sm
        from flashinfer.gdn_kernels.blackwell import gdn_prefill as fgp
        from flashinfer.gdn_kernels.blackwell.gated_delta_net_chunked import GatedDeltaNetChunkedKernel

        self._custream = cuda.CUstream
        num_sm = get_num_sm(torch.device("cuda", torch.cuda.current_device()))
        self._ws_bytes = GatedDeltaNetChunkedKernel.get_workspace_size(num_sm, 1, 16, 32, True)
        if getattr(fgp._get_compiled_cache, "_q36_orig", None) is None:
            orig = fgp._get_compiled_cache

            def recording(*key, **kw):
                d = orig(*key, **kw)
                _SEEN[0] = d
                return d

            recording._q36_orig = orig
            fgp._get_compiled_cache = recording

    def warmup(self, layer: Any) -> None:

        if id(layer) in self._warmed:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self._warmed.add(id(layer))
        if not self.slot:
            return
        ssm = layer.kv_cache[1]
        if ssm.dim() != 4:
            return
        nk = layer.num_k_heads // layer.tp_size
        nv = layer.num_v_heads // layer.tp_size
        T, D, dev = 64, layer.head_k_dim, ssm.device
        g = torch.Generator(device=dev).manual_seed(0)
        q = torch.nn.functional.normalize(torch.randn(T, nk, D, device=dev, generator=g), dim=-1).to(torch.bfloat16)
        k = torch.nn.functional.normalize(torch.randn(T, nk, D, device=dev, generator=g), dim=-1).to(torch.bfloat16)
        v = torch.randn(T, nv, D, device=dev, generator=g).to(torch.bfloat16)
        gate = torch.full((T, nv), 0.99, dtype=torch.float32, device=dev)
        beta = torch.full((T, nv), 0.5, dtype=torch.float32, device=dev)
        out = torch.empty(T, nv, D, dtype=torch.bfloat16, device=dev)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=dev)
        none = torch.full((1,), -1, dtype=torch.int32, device=dev)
        for ck in (False, True):
            self.kernel(
                q, k, v, gate, beta, out, qsl, ssm, ssm, 1.0 / math.sqrt(D),
                checkpoint_every_n_tokens=T if ck else 0,
                cu_checkpoints=torch.tensor([0, 1], dtype=torch.int64, device=dev) if ck else None,
                output_checkpoints=ssm if ck else None,
                state_indices=none, output_state_indices=none,
                checkpoint_state_indices=none if ck else None,
            )
        torch.accelerator.synchronize()
        self.stats["warmups"] += 1

    def step_prefill(self, layer: Any, md: Any, ns_tok: int, qkvz_rows: torch.Tensor) -> StepPrefill | None:

        st = getattr(md, "_q36_lean", None)
        if st is not None:
            return None if st is _UNSUPPORTED else st
        st = self._build(layer, md, ns_tok, qkvz_rows)
        md._q36_lean = _UNSUPPORTED if st is None else st
        if st is None:
            self.stats["unsupported"] += 1
        else:
            self.stats["steps"] += 1
        return st

    def _build(self, layer: Any, md: Any, ns_tok: int, qkvz_rows: torch.Tensor) -> StepPrefill | None:
        from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import gdn_prefill_conv_supported

        q36pf = _q36_prefill(qkvz_rows.device) if self.slot else None
        if (
            md.num_prefills <= 0
            or md.num_decodes != 0
            or (md.num_prefill_tokens >= CP_MIN_TOKENS and q36pf is None)
            or getattr(layer, "gdn_prefill_backend", None) != "flashinfer"
            or getattr(layer, "use_replayssm", False)
            or layer.conv1d.bias is not None
            or layer.activation not in ("silu", "swish")
            or md.non_spec_query_start_loc is None
            or md.prefill_query_start_loc is None
            or md.prefill_state_indices is None
            or md.prefill_has_initial_state is None
            or md.has_initial_state is None
        ):
            return None
        T = md.num_actual_tokens - ns_tok
        if T <= 0 or T > qkvz_rows.shape[0]:
            return None
        qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
        conv_w = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
        if not gdn_prefill_conv_supported(
            qkvz_rows[:T, :qkv_size], conv_w, _conv_state(layer), layer.head_k_dim, layer.head_v_dim
        ):
            return None
        nk = layer.num_k_heads // layer.tp_size
        nv = layer.num_v_heads // layer.tp_size
        dev = qkvz_rows.device
        st = StepPrefill()
        st.T = T
        st.nseq = int(md.num_prefills)
        st.qsl = md.non_spec_query_start_loc
        st.cidx = md.non_spec_state_indices_tensor
        st.has_init = md.has_initial_state
        st.pqsl = md.prefill_query_start_loc
        st.pidx = md.prefill_state_indices
        st.phas = md.prefill_has_initial_state
        st.plan = md.flashinfer_checkpoint_plan
        st.ckpt = md.checkpoint
        if st.plan is not None and st.ckpt is None:
            return None
        st.scale = 1.0 / math.sqrt(layer.head_k_dim)
        st.ckbuf = None
        st.read_idx = st.out_idx = st.ck_blocks = None
        if self.slot:

            pidx = st.pidx.to(torch.int32)
            neg = torch.full_like(pidx, -1)
            st.read_idx = torch.where(st.phas, pidx, neg)
            st.out_idx = torch.where(pidx == NULL_BLOCK_ID, neg, pidx)
            if st.plan is not None:
                st.ck_blocks = _checkpoint_blocks(st.plan, st.ckpt, dev)
        elif st.plan is not None:
            from vllm.v1.worker.workspace import current_workspace_manager

            (buf,) = current_workspace_manager().get_simultaneous(layer._checkpoint_buffer_spec)
            st.ckbuf = buf[: st.plan.num_checkpoints]
        st.layers = 0
        st.fi_ws = None

        st.q36 = q36pf.tables(md, st, ns_tok) if q36pf is not None else None
        if st.q36 is None and md.num_prefill_tokens >= CP_MIN_TOKENS:
            return None
        if st.q36 is not None:
            st.q = st.k = st.v = st.g = st.beta = None
            return st

        bf = qkvz_rows.dtype
        st.q = torch.empty(T, nk, layer.head_k_dim, dtype=bf, device=dev)
        st.k = torch.empty(T, nk, layer.head_k_dim, dtype=bf, device=dev)
        st.v = torch.empty(T, nv, layer.head_v_dim, dtype=bf, device=dev)
        st.g = torch.empty(T, nv, dtype=torch.float32, device=dev)
        st.beta = torch.empty(T, nv, dtype=torch.float32, device=dev)
        return st

    def run(
        self,
        layer: Any,
        st: StepPrefill,
        qkvz_rows: torch.Tensor,
        ba_rows: torch.Tensor,
        out_rows: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        mx: tuple | None = None,
    ) -> None:

        if mx is not None and st.q36 is None:
            raise RuntimeError("q36 GDN prefill: the MXFP8 epilogue needs q36's chain (st.q36)")
        if st.q36 is not None:
            _q36_prefill(qkvz_rows.device).run_layer(layer, st.q36, qkvz_rows, ba_rows, out_rows, mx)
            st.layers += 1
            self.stats["layers"] += 1
            return
        T = st.T
        nv = layer.num_v_heads // layer.tp_size
        qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
        qkv = qkvz_rows[:T, :qkv_size]
        z = qkvz_rows[:T, qkv_size:]
        b = ba_rows[:T, :nv]
        a = ba_rows[:T, nv:]
        w = layer.conv1d.weight
        conv_state = _conv_state(layer)
        ssm = layer.kv_cache[1]
        torch.ops._C.gdn_prefill_conv(
            qkv, w.view(w.size(0), w.size(2)), conv_state, st.qsl, st.cidx, st.has_init, a, b, layer.A_log,
            layer.dt_bias, st.q, st.k, st.v, st.g, st.beta, layer.num_k_heads // layer.tp_size, layer.head_k_dim,
            True, layer.beta_scale, NULL_BLOCK_ID,
        )
        ev = getattr(layer, "_q36_conv_done", None)

        cu_h = None
        if stream is None and _R6_LAYER_LEAN and ev is None:
            cu_h = torch._C._cuda_getCurrentRawStream(ssm.device.index)
        elif stream is None:
            stream = torch.cuda.current_stream()
        if ev is not None:
            ev.record(stream)
        out = out_rows[:T]
        plan = st.plan
        every_n = plan.every_n_tokens if plan is not None else 0
        cu_ck = plan.cu_starts if plan is not None else None
        if self.slot:
            ck_pool = ssm if plan is not None else None
            fn = self._compiled.get((id(layer), plan is not None))
            if fn is None:

                _SEEN[0] = None
                self.kernel(
                    st.q, st.k, st.v, st.g, st.beta, out, st.pqsl, ssm, ssm, st.scale,
                    checkpoint_every_n_tokens=every_n, cu_checkpoints=cu_ck, output_checkpoints=ck_pool,
                    state_indices=st.read_idx, output_state_indices=st.out_idx,
                    checkpoint_state_indices=st.ck_blocks,
                )
                seen = _SEEN[0]
                if seen is not None and "compiled" in seen:
                    self._compiled[(id(layer), plan is not None)] = seen["compiled"]
            else:
                if st.fi_ws is None:

                    st.fi_ws = torch.empty(self._ws_bytes, dtype=torch.int8, device=ssm.device)
                fn(
                    st.q, st.k, st.v, st.g, st.beta, out, st.pqsl, ssm, ssm, st.read_idx, ck_pool, cu_ck,
                    st.out_idx, st.ck_blocks, None, every_n, st.scale, st.fi_ws,
                    self._cu_stream(stream) if cu_h is None else self._cu_stream_h(cu_h),
                )
            if plan is not None:

                if self.q36_export:
                    export_conv(
                        conv_state, qkv, st.qsl, st.ckpt.checkpoint_offsets, st.ckpt.state_indices, NULL_BLOCK_ID,
                        layer.conv_kernel_size - 1,
                    )
                else:
                    layer._checkpoint_exporter.export(st.ckpt, raw_qkv=qkv, conv_state=conv_state, cu_seqlens=st.qsl)
        else:
            from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states
            from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states

            init = gather_initial_states(ssm, st.pidx, st.phas).to(torch.float32)
            fstate = torch.empty(
                (st.nseq, nv, layer.head_v_dim, layer.head_k_dim), dtype=torch.float32, device=ssm.device
            )
            self.kernel(
                st.q, st.k, st.v, st.g, st.beta, out, st.pqsl, init, fstate, st.scale,
                checkpoint_every_n_tokens=every_n, cu_checkpoints=cu_ck, output_checkpoints=st.ckbuf,
                checkpoint_state_indices=plan.slots if plan is not None else None,
            )
            if plan is not None:
                layer._checkpoint_exporter.export(
                    st.ckpt, raw_qkv=qkv, conv_state=conv_state, recurrent_checkpoint=st.ckbuf,
                    recurrent_state=ssm, cu_seqlens=st.qsl, recurrent_rows=plan.rows,
                )
            scatter_states(ssm, fstate, st.pidx)
        if self.q36_norm:
            o2 = out.view(T, -1)
            if nv == 8:
                if not layer._q36_prepared:
                    layer._q36_rt.prepare(layer)
                torch.ops.q36_ops.tp4_gdn_gated_norm(o2, o2, z, layer._q36_params)
            else:
                from vllm.q36.gdn import ops as gops

                gops.gated_norm(o2, o2, z, layer._q36_params)
        elif _R6_NORM_FAST:
            from vllm.q36.mixed_step.r6_triton import gated_norm as _r6_gated_norm

            _r6_gated_norm(layer, out, z.view(T, nv, layer.head_v_dim), out)
        else:
            layer._rms_norm_gated_cuda(out, z.view(T, nv, layer.head_v_dim), out)
        st.layers += 1
        self.stats["layers"] += 1

def _q36_prefill(device: torch.device) -> Any:

    from vllm.q36.gdn_prefill import lean as _q36pf

    return _q36pf.get(device)

def _conv_state(layer: Any) -> torch.Tensor:

    if _R6_LAYER_LEAN:
        c = layer.kv_cache[0]
        kept = layer.__dict__.get("_r6_conv_state")
        if kept is not None and kept[0] is c:
            return kept[1]
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        v = c if is_conv_state_dim_first() else c.transpose(-1, -2)
        layer.__dict__["_r6_conv_state"] = (c, v)
        return v

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    c = layer.kv_cache[0]
    return c if is_conv_state_dim_first() else c.transpose(-1, -2)

def _checkpoint_blocks(plan: Any, ckpt: Any, device: torch.device) -> torch.Tensor:

    assert ckpt.offsets is not None
    from vllm.utils.torch_utils import async_tensor_h2d

    used = [i for i, off in enumerate(ckpt.offsets) if off]
    blocks = ckpt.state_indices[async_tensor_h2d(used, device, torch.int64)].to(torch.int32)
    if plan.slots is None:
        return blocks
    slots = plan.slots
    return torch.where(slots >= 0, blocks[slots.clamp(min=0)], torch.full_like(blocks[:1], -1).expand_as(slots))
