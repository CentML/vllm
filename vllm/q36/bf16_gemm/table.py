# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from vllm.q36.vocab_tail.lm_head import Q36, STOCK, Band, Policy, check_name, parse_table

__all__ = ["GEMMS", "SHIPPED", "MEASURED_VR200", "SKINNY_MAX_T", "Band", "Policy", "STOCK", "Q36", "bands_for",
           "parse_override"]

GEMMS: dict[str, tuple[int, int]] = {"mtp_fc": (2048, 4096), "router": (256, 2048), "in_proj_ba": (64, 2048),
                                     "in_proj_ba_serial": (64, 2048)}

SKINNY_MAX_T = 24

def _one(max_m: int, name: str) -> Band:
    return Band(max_m, ((0, name),))

SHIPPED: dict[str, tuple[Band, ...]] = {
    "mtp_fc": (
        _one(32, "cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8"),
        _one(256, "cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_k2_s8"),
        _one(384, "cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8"),
        _one(512, "cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_s8"),
        _one(1024, "cutedsl_sm107_bf16_t256x96_c2x1_2cta_swap0_rm_s8"),
        _one(1408, "cutedsl_sm107_bf16_t128x256_c2x1_2cta_swap0_rn"),
        _one(14336, "cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn"),
        _one(0, "cutedsl_sm107_bf16_t256x256_c2x1_2cta_swap0_rn"),
    ),
    "router": (
        _one(768, "cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8"),
        _one(3072, "cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8"),
        _one(4096, "cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_s8"),
        _one(5120, "cutedsl_sm107_bf16_t128x128_c2x2_2cta_swap0_rn"),
        _one(8192, "cutedsl_sm107_bf16_t256x96_c2x1_2cta_swap0_rm_s8"),
        _one(0, "cutedsl_sm107_bf16_t128x256_c2x1_2cta_swap0_rn"),
    ),
    "in_proj_ba": (
        _one(14336, "cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8"),
        _one(0, "cutedsl_sm107_bf16_t128x64_c1x1_1cta_swap0_rm"),
    ),
}
SHIPPED["in_proj_ba_serial"] = SHIPPED["in_proj_ba"]

_LT = {
    "r0": "lt:420000003e0100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "r1": "lt:42000000900100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "r2": "lt:42000000210000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f0": "lt:420000003b0100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f1": "lt:420000000f0000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f2": "lt:420000003e0100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f3": "lt:42000000860000002300000001000000000000000000000002000000000005000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f4": "lt:420000001a0000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f5": "lt:42000000900100002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
    "f6": "lt:42000000210000002300000001000000000000000000000001000000000003000100000035fc01000e0000000e0000000e000e00440000000000000000000000",
}
MEASURED_VR200: dict[str, tuple[Band, ...]] = {
    "router": (
        _one(1664, STOCK),
        _one(2176, _LT["r0"]),
        _one(4224, STOCK),
        _one(4608, _LT["r1"]),
        _one(4864, STOCK),
        _one(6784, _LT["r2"]),
        _one(0, STOCK),
    ),
    "in_proj_ba": (
        _one(2048, "cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8"),
        _one(0, STOCK),
    ),
    "in_proj_ba_serial": (
        _one(1600, "cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8"),
        _one(0, STOCK),
    ),
    "mtp_fc": (
        _one(32, "cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8"),
        _one(36, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(38, STOCK),
        _one(39, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(42, STOCK),
        _one(43, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(45, STOCK),
        _one(46, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(47, STOCK),
        _one(85, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(88, STOCK),
        _one(100, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(102, STOCK),
        _one(105, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(106, STOCK),
        _one(127, "cutedsl_sm107_bf16_t128x48_c2x1_2cta_swap0_rm_k2_s8"),
        _one(130, STOCK),
        _one(131, _LT["f0"]),
        _one(160, STOCK),
        _one(190, _LT["f1"]),
        _one(191, STOCK),
        _one(199, _LT["f0"]),
        _one(200, _LT["f2"]),
        _one(203, _LT["f0"]),
        _one(204, _LT["f2"]),
        _one(232, _LT["f0"]),
        _one(240, _LT["f2"]),
        _one(256, _LT["f3"]),
        _one(276, _LT["f4"]),
        _one(318, STOCK),
        _one(342, _LT["f2"]),
        _one(378, _LT["f3"]),
        _one(396, STOCK),
        _one(474, _LT["f4"]),
        _one(480, _LT["f2"]),
        _one(510, STOCK),
        _one(546, _LT["f5"]),
        _one(558, _LT["f4"]),
        _one(576, STOCK),
        _one(636, _LT["f5"]),
        _one(666, _LT["f6"]),
        _one(702, STOCK),
        _one(732, _LT["f5"]),
        _one(768, _LT["f6"]),
        _one(828, STOCK),
        _one(858, _LT["f5"]),
        _one(894, STOCK),
        _one(972, _LT["f6"]),
        _one(1038, STOCK),
        _one(1050, _LT["f6"]),
        _one(1104, STOCK),
        _one(1140, _LT["f6"]),
        _one(0, STOCK),
    ),
}

def parse_override(spec: str) -> dict[str, tuple[Band, ...]]:

    out: dict[str, tuple[Band, ...]] = {}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        gemm, eq, rest = part.partition("=")
        gemm = gemm.strip()
        if not eq or gemm not in GEMMS:
            raise ValueError(f"VLLM_Q36_BF16_GEMM_TABLE entry {part!r}: '<gemm>=<max_m>:<tactic>,...' with gemm in "
                             f"{', '.join(GEMMS)}")
        out[gemm] = parse_table(rest)
    return out

def bands_for(gemm: str, override: str = "") -> tuple[tuple[Band, ...], str]:

    if override:
        o = parse_override(override)
        if gemm in o:
            return o[gemm], "override"
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if sms == 212 and gemm in MEASURED_VR200:
        return MEASURED_VR200[gemm], "VR200-measured"
    return (_one(0, STOCK),), "stock"

assert all(check_name(b.tactics[0][1]) is None for bands in SHIPPED.values() for b in bands)
