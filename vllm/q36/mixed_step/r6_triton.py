# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_I32 = (-(2**31), 2**31)

def _feat(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return (v.dtype, (v.data_ptr() & 15) == 0)
    if v is None:
        return None
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, int):
        return ("i", v == 1, v % 16 == 0, _I32[0] <= v < _I32[1], 0 <= v < 2**64)
    if isinstance(v, float):
        return "f"
    return ("o", type(v).__name__, v)

def _knobs_runtime() -> Any:
    from triton import knobs

    return knobs.runtime

class FastLaunch:
    def __init__(self, kernel: Any) -> None:
        from triton.runtime.autotuner import Heuristics
        from triton.runtime.jit import JITFunction

        fn = kernel
        if isinstance(fn, Heuristics):
            fn = fn.fn
        if not isinstance(fn, JITFunction):
            raise TypeError(f"FastLaunch needs a @triton.jit function (optionally under @triton.heuristics), not {fn!r}")
        self.jit = fn
        self.heur = kernel if isinstance(kernel, Heuristics) else None
        self.name = getattr(getattr(fn, "fn", None), "__name__", repr(fn))
        self.const = tuple(p.is_constexpr for p in fn.params)
        self.nparams = len(fn.params)
        self.names = tuple(p.name for p in fn.params)
        self.defaults = {p.name: p.default for p in fn.params if p.has_default}
        self.cache: dict[tuple, Any] = {}
        self.stats = {"fast": 0, "triton": 0, "checked": 0}

    def _hooks_off(self) -> bool:

        return not self.jit.pre_run_hooks

    def launch(self, grid: tuple[int, ...], device_index: int, opts: dict[str, Any], **kw: Any) -> None:

        if self.heur is not None:
            for v, h in self.heur.values.items():
                kw[v] = h(kw)
        d = self.defaults
        self(grid, tuple(kw[n] if n in kw else d[n] for n in self.names), opts, device_index)

    def __call__(self, grid: tuple[int, ...], vals: tuple, opts: dict[str, Any], device_index: int,
                 key: Any = None) -> None:

        assert len(vals) == self.nparams
        if key is None:
            key = (device_index, tuple(opts.items()),
                   tuple(v if c else _feat(v) for v, c in zip(vals, self.const)))
        k = self.cache.get(key)
        if k is not None and self._hooks_off():
            g1 = grid[1] if len(grid) > 1 else 1
            g2 = grid[2] if len(grid) > 2 else 1
            stream = torch._C._cuda_getCurrentRawStream(device_index)
            rt = _knobs_runtime()

            k.run(grid[0], g1, g2, stream, k.function, k.packed_metadata, k.launch_metadata(grid, stream, *vals),
                  rt.launch_enter_hook, rt.launch_exit_hook, *vals)
            n = self.stats["fast"] = self.stats["fast"] + 1
            if n == 1 or (n >= 1024 and n & (n - 1) == 0):
                logger.info("q36 tp4-prefill fast Triton launch of %s: %s (%d specializations)", self.name,
                            self.stats, len(self.cache))
            return
        k = self.jit.run(*vals, grid=grid, warmup=False, **opts)
        self.stats["triton"] += 1
        if k is None or key in self.cache:
            return

        binder = self.jit.device_caches[device_index][4]
        bound, _, _ = binder(*vals, **opts)
        if len(bound) != len(vals) or any(a is not b for a, b in zip(bound.values(), vals)):
            return
        self.stats["checked"] += 1
        self.cache[key] = k

_NORM: list[Any] = []

def _norm_launcher() -> FastLaunch:
    if not _NORM:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import _LAYER_NORM_FWD_KERNEL

        _NORM.append(FastLaunch(_LAYER_NORM_FWD_KERNEL.kernel))
    return _NORM[0]

class _NormSite:

    __slots__ = ("weight", "w", "bias", "eps", "nbg", "act", "hd", "nh", "block_n", "opts", "skey")

    def __init__(self, layer: Any, num_heads: int, head_dim: int, x: torch.Tensor) -> None:
        from vllm.triton_utils import triton

        norm = layer.norm
        self.weight = norm.weight
        self.w = norm.weight.expand(num_heads, head_dim)
        self.bias = norm.bias
        self.eps = norm.eps
        self.nbg = norm.norm_before_gate
        self.act = norm.activation
        self.hd, self.nh = head_dim, num_heads
        max_fused_size = 65536 // x.element_size()
        self.block_n = min(max_fused_size, triton.next_power_of_2(head_dim))
        if head_dim > self.block_n:
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
        self.opts = {"num_warps": min(max(self.block_n // 256, 1), 8)}
        w2 = self.w

        self.skey = (x.device.index, x.dtype, _feat(w2), _feat(self.bias), _feat(float(self.eps)),
                     _feat(w2.stride(0) if w2.dim() == 2 else head_dim), head_dim, self.block_n,
                     self.bias is not None, self.nbg, self.act, tuple(self.opts.items()))

_SITES: dict[tuple, _NormSite] = {}
_RSTD: dict[int, torch.Tensor] = {}
_SMS: dict[int, int] = {}

def gated_norm(layer: Any, x: torch.Tensor, output_gate: torch.Tensor, out: torch.Tensor) -> None:

    num_tokens, num_heads, head_dim = x.shape
    sk = (id(layer), num_heads, head_dim, x.dtype)
    site = _SITES.get(sk)
    if site is None or site.weight is not layer.norm.weight:
        site = _SITES[sk] = _NormSite(layer, num_heads, head_dim, x)
    dev = x.device.index
    x2 = x.view(num_tokens, num_heads * head_dim)
    o2 = x2 if out is x else out.view(num_tokens, num_heads * head_dim)
    z = output_gate.flatten(-2)
    M = num_tokens
    ngroups = num_heads
    n = ngroups * M
    buf = _RSTD.get(dev)
    if buf is None or buf.numel() < n:
        buf = _RSTD[dev] = torch.empty(max(n, 1 << 16), dtype=torch.float32, device=x.device)
    rstd = buf[:n]

    sm = _SMS.get(dev)
    if sm is None:
        from vllm.utils.platform_utils import num_compute_units

        sm = _SMS[dev] = num_compute_units(dev)
    q = (n + 2 * sm - 1) // (2 * sm)
    rpb = min(1 << (q - 1).bit_length() if q > 1 else 1, 4)
    grid = ((M + rpb - 1) // rpb, ngroups)
    xs, os_, zs = x2.stride(0), o2.stride(0), z.stride(0)
    key = (site.skey, rpb, _feat(M), _feat(xs), _feat(os_), _feat(zs), (x2.data_ptr() & 15) == 0,
           (o2.data_ptr() & 15) == 0, z.dtype, (z.data_ptr() & 15) == 0)
    w = site.w
    vals = (
        x2, o2, w, site.bias, z, None, rstd,
        xs, os_, zs, w.stride(0) if w.dim() == 2 else head_dim,
        M, head_dim, site.eps,
        site.block_n, rpb, site.bias is not None, True, site.nbg, True, site.act,
    )
    _norm_launcher()(grid, vals, site.opts, dev, key)

_PREP: dict[str, FastLaunch] = {}

def prep_launcher(name: str) -> FastLaunch:

    fl = _PREP.get(name)
    if fl is None:
        if name == "zero":
            from vllm.v1.worker.utils import _zero_kv_blocks_kernel as k
        elif name == "write":
            from vllm.v1.worker.gpu.buffer_utils import _apply_write_kernel as k
        elif name == "mamba_pre":
            from vllm.v1.worker.mamba_utils import preprocess_mamba_align_fused_kernel as k
        else:
            raise KeyError(name)
        fl = _PREP[name] = FastLaunch(k)
    return fl
