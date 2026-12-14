# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
import threading
from typing import Any

import torch

HK, HV, D = 16, 32, 128
NO_CKPT_EVERY = 1 << 30
_lock = threading.Lock()

def _sources() -> tuple[str, ...]:
    from vllm.q36.gdn_prefill.fi_chunked import gdn_chunked_vs, gdn_chunked_vs_sm107, gdn_sched_vs

    return (__file__, gdn_chunked_vs.__file__, gdn_chunked_vs_sm107.__file__, gdn_sched_vs.__file__)

class Q36Fi:

    def __init__(self, device: torch.device, hk: int = HK, hv: int = HV):
        from vllm.q36.gdn_prefill.fi_chunked.gdn_chunked_vs import GatedDeltaNetChunkedKernel

        self.device = device
        self.hk = int(hk)
        self.hv = int(hv)
        props = torch.cuda.get_device_properties(device)
        self.nsm = props.multi_processor_count
        self.cc = (props.major, props.minor)

        self.ws_bytes = GatedDeltaNetChunkedKernel.get_workspace_size(self.nsm, 2, self.hk, self.hv, True)
        self.variant = os.environ.get("Q36K_GDN_FI_KERNEL") or ("sm107" if self.cc == (10, 7) else "sm100")
        self._fn: dict[tuple[int, bool, bool], Any] = {}
        self._streams: dict[int, Any] = {}

    def compiled(self, v_split: int, live: bool = False, live_exit: bool = False) -> Any:

        key = (v_split, live, live and live_exit)
        fn = self._fn.get(key)
        if fn is None:
            with _lock:
                fn = self._fn.get(key)
                if fn is None:
                    fn = self._fn[key] = self._compile(v_split, live, live and live_exit)
        return fn

    def _compile(self, v_split: int, live: bool = False, live_exit: bool = False) -> Any:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        from vllm.q36.gdn_prefill.fi_chunked.gdn_chunked_vs import GatedDeltaNetChunkedKernel
        from vllm.q36.gdn_prefill.fi_chunked.gdn_chunked_vs_sm107 import RubinGatedDeltaNetChunkedKernel

        if self.variant == "sm107" and self.cc != (10, 7):
            raise RuntimeError(f"Q36K_GDN_FI_KERNEL=sm107 needs an SM107 GPU (this one is CC {self.cc})")
        kernel_cls = {"sm100": GatedDeltaNetChunkedKernel, "sm107": RubinGatedDeltaNetChunkedKernel}[self.variant]
        dev, bf, nsm = self.device, torch.bfloat16, self.nsm
        T, N = 256, 3
        hk, hv = self.hk, self.hv
        q = torch.zeros(T, hk, D, dtype=bf, device=dev)
        k = torch.zeros(T, hk, D, dtype=bf, device=dev)
        v = torch.zeros(T, hv, D, dtype=bf, device=dev)
        gate = torch.ones(T, hv, dtype=torch.float32, device=dev)
        beta = torch.zeros(T, hv, dtype=torch.float32, device=dev)
        o = torch.zeros(T, hv, D, dtype=bf, device=dev)
        cu = torch.tensor([0, 128, 128, T], dtype=torch.int32, device=dev)
        pool = torch.zeros(N, hv, D, D, dtype=bf, device=dev)
        idx = torch.tensor([1, 2, 1, 2], dtype=torch.int32, device=dev)
        ws = torch.zeros(self.ws_bytes, dtype=torch.int8, device=dev)
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)

        def tok_dyn(t: torch.Tensor) -> Any:
            c = from_dlpack(t, assumed_align=16)
            c.mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(t.dim())), divisibility=1)
            return c

        def pool_dyn(t: torch.Tensor) -> Any:
            c = from_dlpack(t, assumed_align=16)
            c.mark_layout_dynamic()
            return c

        dv = D // v_split
        gdn = kernel_cls(
            io_dtype=cutlass.BFloat16, inverse_dtype=cutlass.BFloat16, acc_dtype=cutlass.Float32,
            state_dtype=cutlass.BFloat16, mma_tiler_qk=(64, 64, 128), mma_tiler_qs=(dv, 64, 128),
            mma_tiler_qkv=(dv, 64, 64), mma_tiler_kv=(dv, 128, 64), max_active_clusters=nsm, num_sm=nsm,
            is_GQA=False, use_initial_state=True, store_final_state=True, enable_checkpoints=True,
            is_persistent=True, v_split=v_split, cg0_split=v_split == 2, c1_reorder=False, cg1_warpgroups=2,
            o_store="cg1" if v_split == 2 else "tma", live_count=live, live_exit=live_exit,
        )
        n_live = torch.ones(1, dtype=torch.int32, device=dev)
        args = (
            gdn, tok_dyn(q), tok_dyn(k), tok_dyn(v), tok_dyn(gate), tok_dyn(beta), tok_dyn(o),
            from_dlpack(cu, assumed_align=4).mark_layout_dynamic(), pool_dyn(pool), pool_dyn(pool),
            from_dlpack(idx, assumed_align=4).mark_layout_dynamic(), pool_dyn(pool),
            from_dlpack(cu, assumed_align=4).mark_layout_dynamic(), cutlass.Int32(128), cutlass.Float32(1.0),
            from_dlpack(ws, assumed_align=16), stream,
        )
        if live:
            args = args + (from_dlpack(n_live, assumed_align=4).mark_layout_dynamic(),)

        def compile_fn() -> Any:
            try:
                from flashinfer.gdn_kernels.device_target import gdn_compile_options

                opts = gdn_compile_options(dev, cute.EnableTVMFFI(True), cute.OptLevel(3))
            except ImportError:
                opts = (cute.EnableTVMFFI(True), cute.OptLevel(3))
            return cute.compile[opts](*args)

        hsfx = "" if (hk, hv) == (HK, HV) else f"_hk{hk}_hv{hv}"
        name = f"q36_gdn_fi{v_split}_{self.variant}_sm{nsm}{hsfx}" + ("_live" if live else "") + ("x" if live_exit else "")
        try:
            from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

            return build_and_load_cute_dsl_kernel("q36_gdn_prefill_fi", name, compile_fn, _sources())
        except ImportError:
            return compile_fn()

    def cu_stream(self, stream: torch.cuda.Stream) -> Any:
        h = stream.cuda_stream
        cs = self._streams.get(h)
        if cs is None:
            import cuda.bindings.driver as cuda

            cs = self._streams[h] = cuda.CUstream(h)
        return cs

    def launch(
        self,
        v_split: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        o: torch.Tensor,
        bounds: torch.Tensor,
        in_pool: torch.Tensor,
        out_pool: torch.Tensor,
        slots: torch.Tensor,
        ck_pool: torch.Tensor,
        ck_idx: torch.Tensor,
        ck_every: int,
        tensormap_ws: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        n_live: torch.Tensor | None = None,
        live_exit: bool = False,
    ) -> None:

        if stream is None:
            stream = torch.cuda.current_stream()
        args = (q, k, v, alpha, beta, o, bounds, in_pool, out_pool, slots, ck_pool, ck_idx, ck_every, 1.0, tensormap_ws,
                self.cu_stream(stream))
        if n_live is not None:
            self.compiled(v_split, True, live_exit)(*args, n_live)
        else:
            self.compiled(v_split)(*args, None)

@functools.cache
def get(device_index: int, hk: int = HK, hv: int = HV) -> Q36Fi:
    return Q36Fi(torch.device("cuda", device_index), hk=hk, hv=hv)
