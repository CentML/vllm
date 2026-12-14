# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.q36.bf16_gemm import table as T
from vllm.q36.vocab_tail import cute_bf16, lt_gemm

logger = init_logger(__name__)

SETS = 2

class Bf16Gemm:
    def __init__(self, gemm: str, device: torch.device, *, pdl: bool, override: str = "", rounding: bool = True):
        self.gemm = gemm
        self.rounding = rounding
        self.bitwise_dropped: list[int] = []
        self.n, self.k = T.GEMMS[gemm]
        bands, self.source = T.bands_for(gemm, override)
        self.policy = T.Policy(bands, T.SHIPPED[gemm])
        self.pdl = pdl
        self.names = [x for x in self.policy.names() if self._allowed(x)]
        self.lt = lt_gemm.LtGemm(device) if any(lt_gemm.is_lt(x) for x in self.names) else None
        self.calls = 0
        self._pick: dict[int, str] = {}

    @property
    def all_stock(self) -> bool:
        return not self.names

    def usable(self) -> bool:
        if any(not lt_gemm.is_lt(x) for x in self.names) and not cute_bf16.available():
            logger.warning("q36 bf16-gemm %s: CuTe DSL or an SM10x GPU unavailable: stock", self.gemm)
            return False
        if self.lt is not None and not lt_gemm.available():
            logger.warning("q36 bf16-gemm %s: FlashInfer's cuBLASLt module unavailable: stock", self.gemm)
            return False
        return True

    def _allowed(self, name: str) -> bool:

        return self.rounding or lt_gemm.is_lt(name) or name in (T.STOCK, T.Q36) or cute_bf16.tactic(name).split_k == 1

    def pick(self, m: int) -> str:
        name = self._pick.get(m)
        if name is None:
            name = T.STOCK if m <= T.SKINNY_MAX_T else self.policy.pick(m)
            if not self._allowed(name):
                name = T.STOCK
            self._pick[m] = name
        return name

    def eligible(self, x: torch.Tensor, w: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[1] == self.k
            and x.data_ptr() % 16 == 0
            and w.dtype == torch.bfloat16
            and tuple(w.shape) == (self.n, self.k)
            and w.is_contiguous()
        )

    def run(self, x: torch.Tensor, w: torch.Tensor, name: str, out: torch.Tensor | None = None) -> torch.Tensor:
        self.calls += 1
        if lt_gemm.is_lt(name):
            assert self.lt is not None
            return self.lt(x, w, name, out)
        return cute_bf16.gemm(x, w, name, self.pdl, out)

    def __call__(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:

        name = self.pick(x.shape[0])
        if name == T.STOCK or not self.eligible(x, w):
            return None
        return self.run(x, w, name)

    def warm(self, w: torch.Tensor, max_m: int = 0) -> list[int]:

        probe = {T.SKINNY_MAX_T + 1, 32, 64, 128, 256, 512, 768, 769, 1024, 1536, 2048, 4096, 8192}
        for b in self.policy.bands:
            if b.max_m:
                probe |= {b.max_m, b.max_m + 1}
        if max_m:
            probe.add(max_m)
        ran = []
        with torch.inference_mode():
            for m in sorted(p for p in probe if p > T.SKINNY_MAX_T and (not max_m or p <= max(max_m, 8192))):
                name = self.pick(m)
                if name == T.STOCK:
                    continue
                x = torch.zeros((m, self.k), dtype=torch.bfloat16, device=w.device)
                self.run(x, w, name)
                ran.append(m)
        torch.cuda.synchronize()
        if not self.rounding:
            self.check_bitwise(w.device, max_m)
        self.calls = 0
        return ran

    def check_bitwise(self, device: torch.device, max_m: int = 0) -> int:

        from torch.nn import functional as F

        cap = min(max(max_m, 8192), 32768)
        rows = [m for m in range(T.SKINNY_MAX_T + 1, cap + 1) if self.pick(m) != T.STOCK]
        if not rows:
            return 0
        g = torch.Generator(device=device).manual_seed(12345)

        def spread(*shape):
            v = torch.randn(*shape, device=device, generator=g)
            e = torch.randint(-8, 9, shape, device=device, generator=g, dtype=torch.int32)
            return (v * ((e + 127) << 23).view(torch.float32)).to(torch.bfloat16)

        sets = [(spread(self.n, self.k), spread(rows[-1], self.k)) for _ in range(SETS)]
        bad = torch.zeros(len(rows), dtype=torch.bool, device=device)
        with torch.inference_mode():
            for i, m in enumerate(rows):
                for w, xs in sets:
                    x = xs[:m]
                    y = self.run(x, w, self.pick(m))
                    s = torch.mm(x, w.t()) if self.gemm == "router" else F.linear(x, w)
                    bad[i] |= (y != s).any()
        for i in bad.nonzero().flatten().tolist():
            self._pick[rows[i]] = T.STOCK
            self.bitwise_dropped.append(rows[i])
        if self.bitwise_dropped:
            logger.info("q36 bf16-gemm %s: %d of %d table rows differ from stock in summation order (bitwise mode): "
                        "stock there (first: %s)", self.gemm, len(self.bitwise_dropped), len(rows),
                        self.bitwise_dropped[:12])
        return len(rows)

    def describe(self) -> str:
        def label(x: str) -> str:
            return lt_gemm.short(x) + ("" if self._allowed(x) else " (rounding off: stock)")

        return "; ".join(
            f"<= {b.max_m if b.max_m else 'inf'}: {'/'.join(label(x) for _, x in b.tactics)}" for b in self.policy.bands
        )

_GEMMS: dict[tuple[str, int], Bf16Gemm] = {}

def get(gemm: str, device: torch.device | None = None) -> Bf16Gemm:

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    key = (gemm, dev.index if dev.index is not None else torch.cuda.current_device())
    g = _GEMMS.get(key)
    if g is None:
        from vllm.q36 import flags_bf16_gemm as F

        g = Bf16Gemm(gemm, dev, pdl=bool(F.PDL.get()), override=F.TABLE.get(), rounding=bool(F.ROUNDING.get()))
        if not g.usable():
            g = Bf16Gemm(gemm, dev, pdl=False, override=f"{gemm}=0:stock")
        _GEMMS[key] = g
    return g

def router_logits(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:

    y = get("router", x.device)(x, gate)
    return y if y is not None else torch.mm(x, gate.t())

def wrap_linear(linear: torch.nn.Module, gemm: str) -> bool:

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    qm = getattr(linear, "quant_method", None)
    if not isinstance(qm, UnquantizedLinearMethod) or getattr(qm, "_q36_bf16_gemm", None):
        return bool(getattr(qm, "_q36_bf16_gemm", None))
    w = getattr(linear, "weight", None)
    n, k = T.GEMMS[gemm]
    if (not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or tuple(w.shape) != (n, k)
            or not w.is_contiguous() or getattr(linear, "bias", None) is not None):
        return False
    g = get(gemm, w.device)

    gs = get("in_proj_ba_serial", w.device) if gemm == "in_proj_ba" else g
    if g.all_stock and gs.all_stock:
        return False
    prev = qm.apply

    def apply(layer, x, bias=None):
        if bias is None and layer is linear and x.shape[-1] == k:
            x2 = x if x.dim() == 2 else x.reshape(-1, k)
            gg = g if gs is g or torch.cuda.is_current_stream_capturing() else gs
            name = gg.pick(x2.shape[0])
            if name != T.STOCK and gg.eligible(x2, layer.weight):
                y = gg.run(x2, layer.weight, name)
                return y if x.dim() == 2 else y.view(*x.shape[:-1], n)
        return prev(layer, x, bias)

    qm.apply = apply
    qm._q36_bf16_gemm = gemm
    return True
