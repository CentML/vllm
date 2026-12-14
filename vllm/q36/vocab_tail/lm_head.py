# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.q36.vocab_tail import cute_bf16, lt_gemm

logger = init_logger(__name__)

STOCK = "stock"
Q36 = "q36"

@dataclass(frozen=True)
class Band:
    max_m: int
    tactics: tuple[tuple[int, str], ...]

    def pick(self, m: int) -> str:
        if len(self.tactics) == 1:
            return self.tactics[0][1]
        return min(self.tactics, key=lambda tn_name: -(-m // tn_name[0]) * tn_name[0])[1]

SHIPPED: dict[tuple[int, int], tuple[Band, ...]] = {
    (248320, 2048): (
        Band(32, ((0, "cutedsl_sm107_bf16_t128x32_c2x1_1cta_swap1_rm"),)),
        Band(256, ((0, "cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn"),)),
        Band(
            0,
            (
                (256, "cutedsl_sm107_bf16_t256x256_c4x1_2cta_swap1_rn"),
                (224, "cutedsl_sm107_bf16_t256x224_c4x1_2cta_swap1_rn"),
                (192, "cutedsl_sm107_bf16_t256x192_c4x1_2cta_swap1_rn"),
                (160, "cutedsl_sm107_bf16_t256x160_c4x1_2cta_swap1_rn"),
            ),
        ),
    ),
}

_LT = {
    "lt0": "lt:420000000a0000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt1": "lt:42000000c20100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt2": "lt:42000000c30100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt3": "lt:42000000c50100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt4": "lt:42000000140000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt5": "lt:42000000200000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt6": "lt:42000000a00100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt7": "lt:42000000960100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt8": "lt:42000000d10100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt9": "lt:42000000f40100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt10": "lt:42000000170000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt11": "lt:42000000cf0100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "lt12": "lt:42000000180000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
}
MEASURED_VR200: dict[tuple[int, int], tuple[Band, ...]] = {
    (248320, 2048): (
        Band(6, ((0, _LT["lt0"]),)),
        Band(12, ((0, _LT["lt1"]),)),
        Band(18, ((0, 'stock'),)),
        Band(24, ((0, _LT["lt2"]),)),
        Band(42, ((0, 'stock'),)),
        Band(48, ((0, _LT["lt3"]),)),
        Band(108, ((0, 'stock'),)),
        Band(126, ((0, _LT["lt4"]),)),
        Band(174, ((0, 'stock'),)),
        Band(192, ((0, _LT["lt5"]),)),
        Band(204, ((0, 'stock'),)),
        Band(210, ((0, 'cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn'),)),
        Band(234, ((0, _LT["lt6"]),)),
        Band(282, ((0, 'stock'),)),
        Band(288, ((0, _LT["lt7"]),)),
        Band(294, ((0, _LT["lt8"]),)),
        Band(348, ((0, 'stock'),)),
        Band(384, ((0, _LT["lt5"]),)),
        Band(396, ((0, 'stock'),)),
        Band(402, ((0, 'lt'),)),
        Band(408, ((0, 'stock'),)),
        Band(414, ((0, 'lt'),)),
        Band(432, ((0, _LT["lt9"]),)),
        Band(510, ((0, 'stock'),)),
        Band(522, ((0, _LT["lt9"]),)),
        Band(528, ((0, 'stock'),)),
        Band(540, ((0, _LT["lt9"]),)),
        Band(552, ((0, 'stock'),)),
        Band(558, ((0, _LT["lt5"]),)),
        Band(576, ((0, 'stock'),)),
        Band(606, ((0, _LT["lt8"]),)),
        Band(612, ((0, 'lt'),)),
        Band(618, ((0, 'stock'),)),
        Band(636, ((0, _LT["lt8"]),)),
        Band(660, ((0, 'cutedsl_sm107_bf16_t256x224_c4x1_2cta_swap1_rn'),)),
        Band(666, ((0, _LT["lt9"]),)),
        Band(720, ((0, _LT["lt6"]),)),
        Band(726, ((0, 'lt'),)),
        Band(732, ((0, _LT["lt10"]),)),
        Band(768, ((0, 'stock'),)),
        Band(780, ((0, _LT["lt8"]),)),
        Band(792, ((0, 'stock'),)),
        Band(798, ((0, _LT["lt8"]),)),
        Band(810, ((0, _LT["lt9"]),)),
        Band(864, ((0, _LT["lt11"]),)),
        Band(894, ((0, _LT["lt12"]),)),
        Band(906, ((0, _LT["lt6"]),)),
        Band(912, ((0, _LT["lt8"]),)),
        Band(936, ((0, _LT["lt6"]),)),
        Band(942, ((0, 'stock'),)),
        Band(948, ((0, _LT["lt6"]),)),
        Band(978, ((0, 'stock'),)),
        Band(984, ((0, 'lt'),)),
        Band(990, ((0, _LT["lt10"]),)),
        Band(996, ((0, 'stock'),)),
        Band(1002, ((0, _LT["lt10"]),)),
        Band(1008, ((0, 'stock'),)),
        Band(1014, ((0, _LT["lt10"]),)),
        Band(1020, ((0, 'stock'),)),
        Band(1116, ((0, _LT["lt8"]),)),
        Band(1122, ((0, _LT["lt11"]),)),
        Band(1152, ((0, 'stock'),)),
        Band(1200, ((0, _LT["lt6"]),)),
        Band(1218, ((0, 'stock'),)),
        Band(1224, ((0, 'lt'),)),
        Band(1236, ((0, 'stock'),)),
        Band(1242, ((0, _LT["lt10"]),)),
        Band(1254, ((0, 'stock'),)),
        Band(1260, ((0, 'lt'),)),
        Band(1278, ((0, 'stock'),)),
        Band(1296, ((0, _LT["lt11"]),)),
        Band(1308, ((0, 'stock'),)),
        Band(1314, ((0, _LT["lt5"]),)),
        Band(1320, ((0, 'lt'),)),
        Band(1332, ((0, 'stock'),)),
        Band(1338, ((0, _LT["lt5"]),)),
        Band(1344, ((0, 'stock'),)),
        Band(1356, ((0, _LT["lt6"]),)),
        Band(1362, ((0, _LT["lt8"]),)),
        Band(1422, ((0, _LT["lt6"]),)),
        Band(1428, ((0, _LT["lt8"]),)),
        Band(1440, ((0, _LT["lt6"]),)),
        Band(1446, ((0, 'stock'),)),
        Band(1452, ((0, 'lt'),)),
        Band(1458, ((0, 'stock'),)),
        Band(1464, ((0, 'lt'),)),
        Band(1470, ((0, _LT["lt10"]),)),
        Band(1482, ((0, 'lt'),)),
        Band(1506, ((0, 'stock'),)),
        Band(1512, ((0, _LT["lt10"]),)),
        Band(1524, ((0, 'stock'),)),
        Band(1530, ((0, _LT["lt10"]),)),
        Band(0, ((0, 'stock'),)),
    ),
}

TP4_TABLE: dict[tuple[int, int], tuple[Band, ...]] = {
    (62080, 2048): (
        Band(32, ((0, "cutedsl_sm107_bf16_t128x32_c2x1_1cta_swap1_rm"),)),
        Band(0, ((0, STOCK),)),
    ),
}

def default_bands(nk: tuple[int, int], table: str) -> tuple[Band, ...] | None:
    if table == "tp4":
        return TP4_TABLE.get(nk)
    if table == "q36":
        return SHIPPED.get(nk)
    if table:
        return parse_table(table)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if nk in MEASURED_VR200 and sms == 212:
        return MEASURED_VR200[nk]
    return SHIPPED.get(nk)

def check_name(name: str) -> None:

    if name in (STOCK, Q36):
        return
    if lt_gemm.is_lt(name):
        lt_gemm.check_name(name)
    else:
        cute_bf16.tactic(name)

def parse_table(spec: str) -> tuple[Band, ...]:

    bands = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        mm, _, name = item.partition(":")
        name = name.strip()
        check_name(name)
        bands.append(Band(int(mm), ((0, name),)))
    if not bands:
        raise ValueError(f"empty lm_head table {spec!r}")
    return tuple(bands)

class Policy:

    def __init__(self, bands: tuple[Band, ...], q36: tuple[Band, ...] | None = None):
        self.bands = bands
        self.q36 = Policy(q36) if q36 else None

    def pick(self, m: int) -> str:
        band = next((b for b in self.bands if b.max_m == 0 or m <= b.max_m), self.bands[-1])
        name = band.pick(m)
        if name == Q36:
            assert self.q36 is not None, "a 'q36' band needs q36's shipped table"
            return self.q36.pick(m)
        return name

    def names(self) -> list[str]:
        out: list[str] = []
        for b in self.bands:
            for _, name in b.tactics:
                if name == Q36 and self.q36 is not None:
                    out += [n for n in self.q36.names() if n not in out]
                elif name not in (STOCK, Q36) and name not in out:
                    out.append(name)
        return out

class Q36LmHeadMethod:

    def __init__(self, inner, weight: torch.Tensor, policy: Policy, pdl: bool):
        self.inner = inner
        self.n, self.k = weight.shape
        self.policy = policy
        self.pdl = pdl
        self.calls = 0
        self.lt = lt_gemm.LtGemm(weight.device) if any(lt_gemm.is_lt(n) for n in policy.names()) else None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def eligible(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None) -> bool:
        w = layer.weight
        return (
            bias is None
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and x.shape[1] == self.k
            and w.dtype == torch.bfloat16
            and tuple(w.shape) == (self.n, self.k)
            and w.is_contiguous()
            and x.data_ptr() % 16 == 0
        )

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if not self.eligible(layer, x, bias):
            return self.inner.apply(layer, x, bias)
        m = x.shape[0]
        name = self.policy.pick(m)
        if name == STOCK:
            return self.inner.apply(layer, x, bias)
        self.calls += 1
        if lt_gemm.is_lt(name):
            assert self.lt is not None
            return self.lt(x, layer.weight, name)
        return cute_bf16.gemm(x, layer.weight, name, self.pdl)

def install(lm_head: torch.nn.Module, *, pdl: bool, table: str = "", warm_max_m: int = 0,
            tp4: bool = False) -> Q36LmHeadMethod | None:

    qm = getattr(lm_head, "quant_method", None)
    if isinstance(qm, Q36LmHeadMethod):
        return qm
    w = getattr(lm_head, "weight", None)
    if qm is None or not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.dim() != 2:
        logger.warning("q36 lm_head (VLLM_Q36_LM_HEAD_CUTE) not applied: not an unquantized BF16 lm_head")
        return None
    if type(qm).__name__ not in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
        logger.warning("q36 lm_head not applied: quant method %s", type(qm).__name__)
        return None
    if tp4 != (table == "tp4") or (tp4 and getattr(lm_head, "tp_size", 1) != 4):
        logger.warning("q36 lm_head not applied: TP4 table %r for a tp_size %d head", table,
                       getattr(lm_head, "tp_size", 1))
        return None
    if getattr(lm_head, "tp_size", 1) > 1 and not tp4:
        logger.warning("q36 lm_head not applied: vocab-parallel lm_head (tp_size %d)", lm_head.tp_size)
        return None
    nk = tuple(w.shape)
    bands = default_bands(nk, table)
    if bands is None:
        logger.warning("q36 lm_head not applied: no tactic table for shape %s", nk)
        return None
    policy = Policy(bands, SHIPPED.get(nk))
    names = policy.names()
    if any(not lt_gemm.is_lt(n) for n in names) and not cute_bf16.available():
        logger.warning("q36 lm_head not applied: CuTe DSL or an SM10x GPU unavailable")
        return None
    if any(lt_gemm.is_lt(n) for n in names) and not lt_gemm.available():
        logger.warning("q36 lm_head not applied: FlashInfer's cuBLASLt module unavailable")
        return None
    wrapper = Q36LmHeadMethod(qm, w, policy, pdl)

    probe = sorted({1, 6, 32, 33, 96, 256, 257, 288, 384, 448, 512, 768, 1024, 1152, 1280, 1536, max(warm_max_m, 1)}
                   | {b.max_m for b in policy.bands if b.max_m} | {b.max_m + 1 for b in policy.bands if b.max_m})
    first_m = {}
    for mm in probe:
        first_m.setdefault(policy.pick(mm), mm)
    with torch.inference_mode():
        for name in names:
            if lt_gemm.is_lt(name):
                continue
            x = torch.zeros((first_m.get(name, 1), nk[1]), dtype=torch.bfloat16, device=w.device)
            cute_bf16.gemm(x, w, name, pdl)
        for mm in probe:
            name = policy.pick(mm)
            if lt_gemm.is_lt(name):
                assert wrapper.lt is not None
                wrapper.lt(torch.zeros((mm, nk[1]), dtype=torch.bfloat16, device=w.device), w, name)

        for mm in probe:
            if policy.pick(mm) == STOCK:
                qm.apply(lm_head, torch.zeros((mm, nk[1]), dtype=torch.bfloat16, device=w.device))
    torch.cuda.synchronize()
    lm_head.quant_method = wrapper
    logger.info(
        "q36 target lm_head on the %s table (VLLM_Q36_LM_HEAD_CUTE, CuTe PDL %s): %s",
        "TP4 (VLLM_Q36_R6_SMALL_LM_HEAD_TP4)" if tp4 else (
            "override" if table else ("VR200-measured" if bands is MEASURED_VR200.get(nk) else "q36 shipped")),
        pdl,
        "; ".join(
            f"<= {b.max_m if b.max_m else 'inf'}: {'/'.join(lt_gemm.short(n) for _, n in b.tactics)}"
            for b in policy.bands
        ),
    )
    return wrapper
