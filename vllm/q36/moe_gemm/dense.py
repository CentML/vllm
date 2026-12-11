# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import time

import torch

from vllm.logger import init_logger
from vllm.q36.flags_moe_gemm import DENSE_SKINNY, DENSE_TUNE, PDL

_LARGE = None
LOW_MIN_M = 9

def low_policy():

    from vllm.q36 import flags_dense_gemm as DG

    if not int(DG.LOWB_DENSE.get()):
        return None
    from vllm.q36.dense_gemm.lowb import low_policy as lp

    return lp()

def large_policy():

    global _LARGE
    if _LARGE is None:
        from vllm.q36 import flags_dense_gemm as DG

        if not DG.DENSE_LARGE:
            return None
        from vllm.q36.dense_gemm.policy import LargePolicy

        _LARGE = LargePolicy(pdl=bool(DG.DENSE_LARGE_PDL), side_cap=int(DG.DENSE_SIDE_CAP.get()),
                             cutlass=bool(DG.DENSE_CUTLASS))
    return _LARGE

logger = init_logger(__name__)

def _r8c4_flag() -> bool:
    from vllm.q36 import flags_dense_gemm as DG

    return bool(DG.LOWB_R8C4) and bool(DENSE_SKINNY)

_R8C4 = _r8c4_flag()
R8C4_MAX_M = 32

R8C4_AUTO_MAX_M = 8
_WRAPPED = 0

def set_r8c4(on: bool) -> None:

    global _R8C4
    _R8C4 = bool(on)

def _wrapper(linear):
    return getattr(getattr(getattr(linear, "quant_method", None), "kernel", None), "_q36_dense", None)

_R8C4_LOGGED: set = set()

def _log_r8c4(what: str, layer, m: int) -> None:

    key = (what, *layer._q36_nk)
    if key not in _R8C4_LOGGED:
        _R8C4_LOGGED.add(key)
        logger.info("q36 lowb-norm: %s (n=%d k=%d, first at m=%d)", what, layer._q36_nk[0], layer._q36_nk[1], m)

def act_sf_layout(linear, m: int) -> int:

    from vllm.q36.moe_gemm import ops

    if not _R8C4 or _WRAPPED == 0 or not 1 <= m <= R8C4_MAX_M:
        return ops.SF_R128C4
    if linear is None:
        return ops.SF_R8C4 if m <= R8C4_AUTO_MAX_M else ops.SF_R128C4
    wrap = _wrapper(linear)
    if wrap is None or getattr(linear, "bias", None) is not None:
        return ops.SF_R128C4
    return ops.SF_R8C4 if wrap.skinny_at(linear, m) else ops.SF_R128C4

SKINNY_MAX_M = 32
SKINNY_FIRST_MAX_M = 8
TUNE_MS = (1, 4, 8, 16, 24, 32)
MARGIN, MIN_GAIN_US, SURVIVOR, MAX_SURVIVORS = 0.02, 0.15, 0.08, 5
STOCK = -1

def grid_point(m: int) -> int:
    for g in TUNE_MS:
        if m <= g:
            return g
    return TUNE_MS[-1]

def band_lo(g: int) -> int:
    i = TUNE_MS.index(g)
    return 1 if i == 0 else TUNE_MS[i - 1] + 1

class DensePolicy:

    def __init__(self):
        self.table: dict[tuple[int, int, int, int], int] = {}
        self.us: dict[tuple[int, int, int, int], dict] = {}
        self._loaded_path: str | None = None

    def cache_path(self) -> str:
        root = os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        name = props.name.replace(" ", "_")
        return os.path.join(root, "q36", f"dense_tactics_{name}_{props.multi_processor_count}sm_v1.json")

    def load(self) -> None:
        path = self.cache_path()
        if self._loaded_path == path:
            return
        self._loaded_path = path
        try:
            with open(path) as f:
                data = json.load(f)
            for key, val in data.items():
                self.table[tuple(int(v) for v in key.split(","))] = int(val)
            logger.info("q36 dense tactics: %d entries from %s", len(data), path)
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        path = self.cache_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({",".join(map(str, k)): v for k, v in sorted(self.table.items())}, f, indent=0)
        os.replace(tmp, path)

    def tactic(self, layer, m: int, max_ctas: int = 0) -> int:
        n, k = layer._q36_nk
        if m > SKINNY_MAX_M:
            return STOCK
        g = grid_point(m)
        key = (n, k, max_ctas, g)
        t = self.table.get(key)
        if t is None:
            t = self._untuned(layer, g, max_ctas)
            self.table[key] = t
        if _PIN and t != STOCK:
            t = _pinned(key, t)
        if t != STOCK and t not in _skinny_tactics(m, n, k):

            valid = _skinny_tactics(m, n, k, max_ctas)
            return valid[0] if valid else STOCK
        return t

    def _untuned(self, layer, g: int, max_ctas: int) -> int:
        n, k = layer._q36_nk
        valid = _skinny_tactics(g, n, k, max_ctas)
        from vllm.q36.tp4 import runtime as tp4_rt

        cap_m = SKINNY_MAX_M if tp4_rt.moe_enabled() else SKINNY_FIRST_MAX_M
        if g <= cap_m and valid:

            return valid[-1]
        return STOCK if not valid or max_ctas == 0 else valid[-1]

_Q36_SKINNY_PIN = {
    (2048, 4096, 0): {1: 5, 4: 5, 8: 5, 16: 5, 24: 5},
    (1024, 2048, 32): {1: 2, 4: 2, 8: 2, 16: 2},
}

def _pin_on() -> bool:
    from vllm.q36.flags_moe_gemm import LOWB_SKINNY_PIN

    return bool(LOWB_SKINNY_PIN)

_PIN = _pin_on()

def _pinned(key, t: int) -> int:
    n, k, cap, g = key
    p = _Q36_SKINNY_PIN.get((n, k, cap), {}).get(g)
    if p is None or p // 2 != t // 2:
        return t
    return p

_POLICY = DensePolicy()

def policy() -> DensePolicy:
    return _POLICY

def _skinny_tactics(m: int, n: int, k: int, max_ctas: int = 0) -> list[int]:
    from vllm.q36.moe_gemm import ops

    ts = ops.mxskinny_tactics(m, n, k, torch.cuda.current_device())
    if max_ctas > 0:
        ts = [t for t in ts if ops.mxskinny_ctas(t, n) <= max_ctas]
    return ts

def _as_mxfp8(layer, x, layout: int | None = None):

    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

    if isinstance(x, QuantizedActivation):
        return x.data, x.scale, x.data.shape[0], x.orig_dtype, x.orig_shape
    from vllm.q36.moe_gemm import ops

    k = layer._q36_nk[1]
    x2 = x.reshape(-1, k)
    if layout is None:
        q, sf = ops.act_quant(x2, k, pdl=bool(PDL))
    else:
        q, sf = ops.act_quant(x2, k, pdl=bool(PDL), layout=layout)
    return q, sf, x2.shape[0], x.dtype, x.shape

class Q36DenseMxfp8:

    def __init__(self, stock_apply, layer):
        self.stock_apply = stock_apply
        w = layer.weight
        n_pad, k = w.shape[1], w.shape[0]
        self.wq = w.t()
        assert self.wq.is_contiguous(), "q36 skinny MXFP8: expected the CuTe-DSL weight layout"
        layer._q36_nk = (n_pad, k)
        self.n = layer.output_size_per_partition
        self.max_ctas = 0
        self.large = large_policy()
        self.low = low_policy()
        self.relayouts = 0
        self.tp4_push = False

    def plan(self, layer, m: int, has_bias: bool = False):

        n_pad, k = layer._q36_nk
        if m > SKINNY_MAX_M and not has_bias and self.large is not None:
            c = self.large.select(n_pad, k, self.max_ctas, m)
            if c is not None:
                return "large", c
        t = _POLICY.tactic(layer, m, self.max_ctas) if m > 0 else STOCK
        if self.low is not None and not has_bias and LOW_MIN_M <= m <= SKINNY_MAX_M:
            c = self.low.select(n_pad, k, self.max_ctas, m, t == STOCK)
            if c is not None:
                return "low", c
        if t == STOCK or has_bias:
            return "stock", None
        return "skinny", t

    def skinny_at(self, layer, m: int, has_bias: bool = False) -> bool:

        kind, c = self.plan(layer, m, has_bias)
        if kind == "skinny":
            return True
        if kind == "low":
            from vllm.q36.dense_gemm.lowb import Skinny

            return isinstance(c, Skinny)
        return False

    def _r8c4_input(self, layer, x, bias):

        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
        from vllm.q36.moe_gemm import ops

        k = layer._q36_nk[1]
        if isinstance(x, QuantizedActivation):
            m = x.data.shape[0]
            if m == 0 or ops.sf_layout_of(x.scale, m, k) != ops.SF_R8C4:
                return x
            if self.skinny_at(layer, m, bias is not None):
                _log_r8c4("R8c4 activation into the skinny GEMM", layer, m)
                return x
            self.relayouts += 1
            if self.relayouts == 1:
                logger.warning("q36 lowb-norm: R8c4 activation re-laid out to R128c4 for a non-skinny call "
                               "(n=%d k=%d m=%d %s)", layer._q36_nk[0], k, m, self.plan(layer, m, bias is not None)[0])
            sf = ops.sf_relayout(x.scale, m, k, ops.SF_R8C4, ops.SF_R128C4, pdl=bool(PDL))
            return QuantizedActivation(data=x.data, scale=sf, orig_dtype=x.orig_dtype, orig_shape=x.orig_shape,
                                       quant_key=kMxfp8Dynamic)
        m = x.reshape(-1, k).shape[0]
        if 1 <= m <= R8C4_MAX_M and x.dtype == torch.bfloat16 and self.skinny_at(layer, m, bias is not None):
            _log_r8c4("bf16 input quantized in R8c4 for the skinny GEMM", layer, m)
            q, sf, m, dt, shape = _as_mxfp8(layer, x, ops.SF_R8C4)
            return QuantizedActivation(data=q, scale=sf, orig_dtype=dt, orig_shape=shape, quant_key=kMxfp8Dynamic)
        return x

    def _run_pinned(self, c, layer, x):

        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.q36.moe_gemm import ops

        n_pad, k = layer._q36_nk
        q, sf, m, dt, shape = _as_mxfp8(layer, x)
        if dt == torch.bfloat16:
            y = torch.empty((m, n_pad), dtype=dt, device=q.device)

            sfv = sf.reshape(-1)
            sfv = sfv if ops.sf_layout_of(sfv, m, k) == ops.SF_R8C4 else sfv[:ops.r128_sf_bytes(m, k)]
            c.run(q.contiguous(), sfv, layer.weight, layer.weight_scale, y)
            if n_pad != self.n:
                y = y[:, :self.n].contiguous()
            return y.view(*shape[:-1], self.n), x
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

        return None, QuantizedActivation(data=q, scale=sf, orig_dtype=dt, orig_shape=shape, quant_key=kMxfp8Dynamic)

    def __call__(self, layer, x, bias=None):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.q36.moe_gemm import ops

        if _R8C4:
            x = self._r8c4_input(layer, x, bias)
        m = x.data.shape[0] if isinstance(x, QuantizedActivation) else x.reshape(-1, layer._q36_nk[1]).shape[0]
        if m > SKINNY_MAX_M and bias is None and self.large is not None:

            n_pad, k = layer._q36_nk
            c = self.large.select(n_pad, k, self.max_ctas, m)
            if c is not None:
                y, x = self._run_pinned(c, layer, x)
                if y is not None:
                    return y
        t = _POLICY.tactic(layer, m, self.max_ctas) if m > 0 else STOCK
        if self.low is not None and bias is None and LOW_MIN_M <= m <= SKINNY_MAX_M:

            n_pad, k = layer._q36_nk
            c = self.low.select(n_pad, k, self.max_ctas, m, t == STOCK)
            if c is not None:
                y, x = self._run_pinned(c, layer, x)
                if y is not None:
                    return y
        if t == STOCK or bias is not None:
            if not isinstance(x, QuantizedActivation):

                from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

                q, sf, m2, dt, shape = _as_mxfp8(layer, x)
                x = QuantizedActivation(data=q, scale=sf, orig_dtype=dt, orig_shape=shape, quant_key=kMxfp8Dynamic)
            return self.stock_apply(layer, x, bias)
        q, sf, m, dt, shape = _as_mxfp8(layer, x)
        if self.tp4_push and m <= SKINNY_MAX_M and len(shape) == 2 and dt == torch.bfloat16:
            from vllm.q36.tp4 import comm as tp4_comm, norm as tp4_norm

            ctx = tp4_comm.get_comm()
            if m <= ctx.hidden.max_rows:
                sf_l = ops.sf_layout_of(sf, m, layer._q36_nk[1])
                tp4_comm.mxskinny_push(ctx.hidden, q.contiguous(), sf.reshape(-1), self.wq,
                                       layer.weight_scale, m, t, pdl=bool(PDL), sf_layout=sf_l)
                return tp4_norm.Q36PushedOut(m, q.device)
        y = torch.empty((m, self.n), dtype=dt, device=q.device)
        ops.mxskinny(y, q, sf, self.wq, layer.weight_scale, m, t, bool(PDL))
        return y.view(*shape[:-1], self.n)

def is_cutedsl_mxfp8(layer) -> bool:
    qm = getattr(layer, "quant_method", None)
    kern = getattr(qm, "kernel", None)
    return type(kern).__name__ == "FlashInferCutedslMxfp8LinearKernel"

def install_layer(layer, max_ctas: int = 0) -> bool:

    if not DENSE_SKINNY or not is_cutedsl_mxfp8(layer):
        return False
    from vllm.q36.moe_gemm import ops

    if not ops.ensure():
        return False
    global _WRAPPED
    kern = layer.quant_method.kernel
    wrap = getattr(kern, "_q36_dense", None)
    if wrap is None:
        wrap = Q36DenseMxfp8(kern.apply_weights, layer)
        kern._q36_dense = wrap
        kern.apply_weights = wrap
        _WRAPPED += 1
    wrap.max_ctas = max_ctas
    return True

def _time_graph(fn, iters: int) -> float:

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(iters):
                fn()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        best = min(best, a.elapsed_time(b) * 1000.0 / iters)
    return best

def tune_layer(layer, max_ctas: int = 0, copies_bytes: int = 512 << 20) -> None:

    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.q36.moe_gemm import ops

    wrap = layer.quant_method.kernel._q36_dense
    n, k = layer._q36_nk
    done = [g for g in TUNE_MS if (n, k, max_ctas, g) in _POLICY.table]
    if len(done) == len(TUNE_MS):
        return
    copies = max(1, min(64, copies_bytes // (n * k)))
    wq = [wrap.wq.clone() for _ in range(copies)]
    ws = [layer.weight_scale.clone() for _ in range(copies)]
    x = torch.randn(SKINNY_MAX_M, k, device=wq[0].device).to(torch.bfloat16)
    q, sf = ops.act_quant(x, k)
    stock_layers = []
    for i in range(copies):

        sl = torch.nn.Module()
        sl.weight = torch.nn.Parameter(wq[i].t(), requires_grad=False)
        sl.weight_scale = torch.nn.Parameter(ws[i], requires_grad=False)
        sl.output_size_per_partition = layer.output_size_per_partition
        sl.params_dtype = torch.bfloat16
        stock_layers.append(sl)

    def runner(t, m):
        qa = QuantizedActivation(data=q[:m], scale=ops.act_quant(x[:m], k)[1], orig_dtype=torch.bfloat16,
                                 orig_shape=torch.Size((m, k)), quant_key=kMxfp8Dynamic)
        y = torch.empty((m, wrap.n), dtype=torch.bfloat16, device=x.device)
        it = [0]

        def fn():
            i = it[0] % copies
            it[0] += 1
            if t == STOCK:
                wrap.stock_apply(stock_layers[i], qa)
            else:
                ops.mxskinny(y, qa.data, qa.scale, wq[i], ws[i], m, t, bool(PDL))
        return fn

    t0 = time.perf_counter()
    for g in TUNE_MS:
        key = (n, k, max_ctas, g)
        if key in _POLICY.table:
            continue
        skinny = _skinny_tactics(g, n, k, max_ctas)
        cands = list(skinny) if (g <= SKINNY_FIRST_MAX_M and skinny) else list(skinny) + [STOCK]
        if max_ctas > 0 and skinny:
            cands = list(skinny)
        if not cands:
            _POLICY.table[key] = STOCK
            continue
        iters = max(8, copies)
        us = {c: _time_graph(runner(c, g), iters) for c in cands}
        best_us = min(us.values())
        r2 = sorted(cands, key=lambda c: us[c])
        r2 = [c for c in r2 if us[c] <= best_us * (1 + SURVIVOR)][:MAX_SURVIVORS]
        baseline = STOCK if STOCK in cands else None
        if baseline is not None and baseline not in r2:
            r2.append(baseline)
        lo = band_lo(g)
        if lo < g:
            r2 = [c for c in r2 if c == STOCK or c in _skinny_tactics(lo, n, k, max_ctas)] or r2
        us2 = {}
        for c in r2:
            hi = _time_graph(runner(c, g), iters)
            us2[c] = hi if lo == g else 0.5 * (hi + _time_graph(runner(c, lo), iters))
        best = min(r2, key=lambda c: us2[c])
        if baseline is not None and best != baseline:
            if not (us2[baseline] - us2[best] >= MIN_GAIN_US and us2[best] < us2[baseline] * (1 - MARGIN)):
                best = baseline
        _POLICY.table[key] = best
        _POLICY.us[key] = {str(c): round(v, 2) for c, v in us2.items()}
    logger.info("q36 dense tune n=%d k=%d cap=%d: %s (%.1f s)", n, k, max_ctas,
                {g: _POLICY.table[(n, k, max_ctas, g)] for g in TUNE_MS}, time.perf_counter() - t0)

def tune_all(layers_caps: list[tuple[object, int]]) -> None:

    if DENSE_TUNE:
        import torch.distributed as dist
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size, get_tp_group

        tp = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank() if tp > 1 else 0
        if rank == 0:
            _POLICY.load()
            seen = set()
            for layer, cap in layers_caps:
                key = (*layer._q36_nk, cap)
                if key in seen:
                    continue
                seen.add(key)
                tune_layer(layer, cap)
            _POLICY.save()
        if tp > 1:
            box = [_POLICY.table if rank == 0 else None]
            dist.broadcast_object_list(box, src=0, group=get_tp_group().cpu_group)
            if rank != 0:
                _POLICY.table = box[0]
    large_setup(layers_caps)
    if low_policy() is not None:
        from vllm.q36.dense_gemm import lowb

        lowb.setup(layers_caps, bool(DENSE_TUNE))

_LARGE_DONE: set = set()

def _max_rows() -> int:
    try:
        from vllm.config import get_current_vllm_config

        return int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)
    except Exception:  # noqa: BLE001
        return 32768

def large_setup(layers_caps: list[tuple[object, int]]) -> None:

    pol = large_policy()
    if pol is None:
        return
    from vllm.q36.dense_gemm import policy as P

    max_m = max(P.LARGE_MIN_M, min(_max_rows(), P.TUNE_MS[-1]))
    shapes = {}
    for layer, cap in layers_caps:
        n, k = layer._q36_nk
        key = (n, k, pol.cap_of(cap))
        if key not in _LARGE_DONE and key not in shapes:
            shapes[key] = (max_m, layer)
    if not shapes:
        return
    device = next(iter(shapes.values()))[1].weight.device
    t0 = time.perf_counter()
    data = P.tune(pol, shapes, device) if DENSE_TUNE else pol.load()
    pol.install_points(data, shapes)
    warmed = pol.warm(shapes, device)
    _LARGE_DONE.update(shapes)
    logger.info("q36 dense-gemm: shapes %s up to %d rows (%s), %d warm launches, %.1f s",
                sorted(shapes), max_m, "tuned" if DENSE_TUNE else "cache / shipped / heuristic", warmed,
                time.perf_counter() - t0)
