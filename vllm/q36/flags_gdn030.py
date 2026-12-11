# SPDX-License-Identifier: Apache-2.0

from vllm.q36.flags import define

FAMILIES = ("small", "mid", "mid3", "persistent")
CHOICES = FAMILIES + ("mixed",)

def _families(raw: str) -> frozenset:

    v = raw.strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return frozenset()
    if v in ("1", "all", "on", "true", "yes"):
        return frozenset(CHOICES)
    out = frozenset(x.strip() for x in v.replace("+", ",").split(",") if x.strip())
    bad = sorted(out - set(CHOICES))
    if bad:
        raise ValueError(f"unknown 0.3.0 GDN decode families {bad} (have {list(CHOICES)})")
    return out

GDN_DECODE_030 = define(
    "VLLM_Q36_GDN_DECODE_030",
    'Configure gdn decode 030.',
    default=frozenset(),
    parse=_families,
)

def _bands(raw: str) -> tuple:

    out = []
    for part in raw.replace("+", ",").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        lo_i, hi_i = int(lo), int(hi or lo)
        if lo_i < 1 or hi_i < lo_i:
            raise ValueError(f"bad 0.3.0 GDN decode band {part!r}")
        out.append((lo_i, hi_i))
    return tuple(out)

GDN_DECODE_030_BAND = define(
    "VLLM_Q36_GDN_DECODE_030_BAND",
    "decoder-count bands for VLLM_Q36_GDN_DECODE_030's decode-only families, 'lo-hi' comma or + list (e.g. '3-8'); "
    "'' = every decoder count of the listed families",
    default=None,
    parse=_bands,
)
